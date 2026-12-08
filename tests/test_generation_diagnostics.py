"""Tests for generation failure diagnostics across result export."""

import copy
import json
import typing as t
from dataclasses import replace
from functools import partial
from pathlib import Path
from unittest.mock import create_autospec

import pytest
import torch
from datasets import Dataset
from evaluate import EvaluationModule
from sklearn.metrics import accuracy_score

from euroeval.benchmark_modules import BenchmarkModule
from euroeval.data_models import (
    BenchmarkConfig,
    BenchmarkResult,
    DatasetConfig,
    GenerativeModelOutput,
    ModelConfig,
)
from euroeval.dataset_configs.faroese import FOSENT_CONFIG
from euroeval.enums import BatchingPreference, InferenceBackend, ModelType
from euroeval.generation import generate_single_iteration
from euroeval.metrics import accuracy_metric
from euroeval.model_cache import ModelCache
from euroeval.scores import log_scores
from euroeval.task_group_utils import sequence_classification
from euroeval.types import FailedInstance, IterationScores


@pytest.mark.parametrize(
    ("valid_outputs", "expected_accuracy", "expected_failed_indices"),
    [(False, 0.5, [0, 1]), (True, 1.0, [])],
    ids=["correct-and-incorrect-fallbacks", "valid-answers"],
)
def test_iteration_preserves_all_parser_failures_through_export(
    tmp_path: Path,
    model_config: ModelConfig,
    valid_outputs: bool,
    expected_accuracy: float,
    expected_failed_indices: list[int],
) -> None:
    """Preserve parser failures even when fallback prediction matches the gold label.

    Args:
        tmp_path:
            Temporary location for cache and exported records.
        model_config:
            Offline model configuration fixture.
        valid_outputs:
            Whether the model returns valid labels instead of empty outputs.
        expected_accuracy:
            Accuracy implied by the supplied answers and gold labels.
        expected_failed_indices:
            Samples whose outputs cannot be parsed.
    """
    dataset, dataset_config, benchmark_config, model, cache = _evaluation_setup(
        tmp_path=tmp_path, model_config=model_config, valid_outputs=valid_outputs
    )
    scores = generate_single_iteration(
        dataset=dataset,
        model=model,
        dataset_config=dataset_config,
        benchmark_config=benchmark_config,
        cache=cache,
    )

    assert scores["accuracy"] == pytest.approx(expected_accuracy)
    assert "raw_failed_instances" not in scores
    failures = t.cast(list[FailedInstance], scores["failed_instances"])
    assert [failure["sample_index"] for failure in failures] == expected_failed_indices
    assert all(failure["error"] for failure in failures)

    result_scores = log_scores(
        dataset_name=dataset_config.name,
        metrics=dataset_config.task.metrics,
        scores=[scores],
        model_id=model_config.model_id,
        model_revision=model_config.revision,
        model_param=model_config.param,
    )
    total_scores = t.cast(dict[str, float], result_scores["total"])
    assert total_scores["num_failed_instances"] == len(expected_failed_indices)
    assert total_scores["test_accuracy"] == pytest.approx(100 * expected_accuracy)
    result = BenchmarkResult(
        dataset=dataset_config.name,
        task=dataset_config.task.name,
        languages=["fo"],
        model=model_config.model_id,
        results=result_scores,
        num_model_parameters=0,
        max_sequence_length=0,
        vocabulary_size=0,
        merge=False,
        generative=True,
        generative_type=None,
        few_shot=False,
        validation_split=False,
    )
    exported = result.to_eee_dict()
    evaluations = t.cast(list[dict[str, object]], exported["evaluation_results"])
    assert len(evaluations) == 1
    evaluation = evaluations[0]
    assert evaluation["evaluation_name"] == "test_accuracy"
    score_details = t.cast(dict[str, object], evaluation["score_details"])
    details = t.cast(dict[str, str], score_details["details"])
    assert float(details["num_failed_instances"]) == len(expected_failed_indices)
    assert score_details["score"] == pytest.approx(100 * expected_accuracy)
    eval_library = t.cast(dict[str, object], exported["eval_library"])
    additional_details = t.cast(dict[str, str], eval_library["additional_details"])
    encoded_raw = json.loads(additional_details["raw_results"])
    assert isinstance(encoded_raw, list)
    exported_failures = encoded_raw[0]["failed_instances"]
    assert exported_failures == failures
    path = tmp_path / "results.jsonl"
    result.append_to_results(results_path=path)
    restored = BenchmarkResult.from_jsonl(results_path=path)
    assert len(restored) == 1
    restored_raw = t.cast(dict[str, object], restored[0].results)["raw"]
    restored_scores = t.cast(list[IterationScores], restored_raw)[0]
    restored_failures = t.cast(
        list[FailedInstance], restored_scores["failed_instances"]
    )
    assert restored_failures == failures


def _evaluation_setup(
    tmp_path: Path, model_config: ModelConfig, valid_outputs: bool = False
) -> tuple[Dataset, DatasetConfig, BenchmarkConfig, BenchmarkModule, ModelCache]:
    """Build a real classification evaluation with inference isolated at the model.

    Args:
        tmp_path:
            Directory for the generated-output cache.
        model_config:
            Offline model configuration supplied by the test fixture.
        valid_outputs:
            Whether inference produces the declared positive and negative labels.

    Returns:
        The dataset, dataset configuration, benchmark configuration, model, and cache.
    """
    dataset_config = copy.copy(FOSENT_CONFIG)
    metric = copy.copy(accuracy_metric)
    metric_backend = create_autospec(EvaluationModule, instance=True)
    metric_backend.compute.side_effect = lambda *, predictions, references: {
        "accuracy": accuracy_score(y_true=references, y_pred=predictions)
    }
    metric.metric = metric_backend
    dataset_config.task = replace(FOSENT_CONFIG.task, metrics=[metric])
    dataset_config.allow_invalid_model_outputs = True
    dataset_config.bootstrap_samples = True
    dataset = Dataset.from_dict(
        {
            "text": ["unique diagnostic input one", "unique diagnostic input two"],
            "prompt": ["prompt one", "prompt two"],
            "label": ["positive", "negative"],
        }
    )
    benchmark_config = BenchmarkConfig(
        datasets=[dataset_config],
        languages=list(dataset_config.languages),
        finetuning_batch_size=1,
        raise_errors=False,
        cache_dir=str(tmp_path),
        api_key=None,
        api_base=None,
        api_version=None,
        progress_bar=False,
        save_results=False,
        device=torch.device("cpu"),
        trust_remote_code=False,
        clear_model_cache=False,
        evaluate_test_split=False,
        few_shot=False,
        num_iterations=1,
        gpu_memory_utilization=0.8,
        attention_backend=None,
        requires_safetensors=False,
        generative_type=None,
        download_only=False,
        force=False,
        verbose=False,
        debug=False,
        run_with_cli=False,
        max_context_length=None,
        vocabulary_size=None,
        num_parameters=None,
    )
    real_model_config = replace(
        model_config,
        model_type=ModelType.GENERATIVE,
        inference_backend=InferenceBackend.LITELLM,
    )
    model = create_autospec(BenchmarkModule, instance=True)
    model.model_config = real_model_config
    model.batching_preference = BatchingPreference.ALL_AT_ONCE
    model.generate.side_effect = lambda inputs, **kwargs: GenerativeModelOutput(
        sequences=(
            [
                dataset_config.prompt_label_mapping[label]
                for label in ["positive", "negative"]
            ]
            if valid_outputs
            else [""] * len(inputs["text"])
        ),
        scores=None,
    )
    model.extract_labels_from_generation = partial(
        sequence_classification.extract_labels_from_generation,
        dataset_config=dataset_config,
        model_config=real_model_config,
        first_label_token_mapping=False,
    )
    model.compute_metrics = partial(
        sequence_classification.compute_metrics, dataset_config=dataset_config
    )
    cache = ModelCache(
        model_cache_dir=tmp_path,
        cache_name="diagnostics.json",
        max_generated_tokens=dataset_config.max_generated_tokens,
        progress_bar=False,
        store_metadata=False,
        indent_json_when_saving=False,
    )
    return dataset, dataset_config, benchmark_config, model, cache
