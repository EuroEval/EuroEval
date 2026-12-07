"""Regression tests for sequence-classification logprob fallback."""

import dataclasses

import pytest

from euroeval.data_models import DatasetConfig, GenerativeModelOutput, ModelConfig
from euroeval.enums import InferenceBackend, ModelType, TaskGroup
from euroeval.exceptions import InvalidBenchmark
from euroeval.languages import DANISH
from euroeval.task_group_utils.sequence_classification import (
    extract_labels_from_generation,
)
from euroeval.tasks import SENT


def test_failed_fallback_records_global_sample_index() -> None:
    """Fallback failure indices refer to the original batch ordering."""
    labels, output = _extract(
        sequences=["negative", "unrelated"], scores=[[[("P", -0.1), ("N", -2.0)]], []]
    )

    assert labels == ["positive", "positive"]
    assert [failure["sample_index"] for failure in output.failed_instances] == [1]


def _extract(
    *,
    sequences: list[str],
    scores: list[list[list[tuple[str, float]]]] | None,
    prompts: list[str] | None = None,
    config: DatasetConfig | None = None,
) -> tuple[list[str], GenerativeModelOutput]:
    """Extract labels from a synthetic model output.

    Args:
        sequences:
            Generated text, deliberately independent of synthetic scores.
        scores:
            Per-sample token scores, or None when unavailable.
        prompts:
            Prompts corresponding to each sequence.
        config:
            Dataset configuration to exercise.

    Returns:
        Extracted labels and the output, including any failed-instance records.
    """
    output = GenerativeModelOutput(sequences=sequences, scores=scores)
    labels = extract_labels_from_generation(
        input_batch={"prompt": prompts or [""] * len(sequences)},
        model_output=output,
        dataset_config=config or _dataset_config(),
        model_config=_model_config(),
        first_label_token_mapping={"positive": "P", "negative": "N"},
    )
    return list(labels), output


def _dataset_config(*, requires_logprobs: bool = False) -> DatasetConfig:
    """Build a sequence-classification dataset configuration.

    Args:
        requires_logprobs:
            Whether the task requires usable log probabilities.

    Returns:
        A dataset configuration with positive and negative labels.
    """
    return DatasetConfig(
        name="fallback-test",
        pretty_name="Fallback test",
        source="fallback-test",
        task=dataclasses.replace(SENT, requires_logprobs=requires_logprobs),
        languages=[DANISH],
        labels=["positive", "negative"],
        prompt_label_mapping="auto",
        allow_invalid_model_outputs=True,
    )


def _model_config() -> ModelConfig:
    """Build a model configuration for extraction tests.

    Returns:
        A model configuration with no inference dependencies.
    """
    return ModelConfig(
        model_id="test-model",
        revision="main",
        param=None,
        task="sentiment-analysis",
        languages=[DANISH],
        inference_backend=InferenceBackend.HUGGINGFACE,
        merge=False,
        model_type=ModelType.GENERATIVE,
        fresh=False,
        model_cache_dir=".",
        adapter_base_model_id=None,
    )


def test_multiple_choice_logprobs_use_each_rows_candidates() -> None:
    """Score candidates are resolved against each prompt's own choices."""
    config = _dataset_config()
    config.task = dataclasses.replace(
        config.task, task_group=TaskGroup.MULTIPLE_CHOICE_CLASSIFICATION
    )
    labels, _ = _extract(
        sequences=["A", "B"],
        scores=[[[("A", -0.1)]], [[("B", -0.1)]]],
        prompts=["Choices: A. red, B. blue", "Choices: A. red, B. green"],
        config=config,
    )

    assert labels == ["red", "green"]


def test_required_logprobs_reject_unusable_row() -> None:
    """A required but ambiguous score row aborts extraction."""
    with pytest.raises(InvalidBenchmark):
        _extract(
            sequences=["positive"],
            scores=[[[("P", -0.1), ("P", -0.2)]]],
            config=_dataset_config(requires_logprobs=True),
        )


def test_score_prediction_is_stable_when_mixed_with_fallback_rows() -> None:
    """A usable score row stays authoritative among unusable rows."""
    alone, _ = _extract(sequences=["negative"], scores=[[[("P", -0.1), ("N", -2.0)]]])
    mixed, _ = _extract(
        sequences=["negative", "positive", "positive"],
        scores=[[[("P", -0.1), ("N", -2.0)]], [], [[("P", -0.2), ("N", -1.0)]]],
    )
    permuted, _ = _extract(
        sequences=["positive", "negative", "positive"],
        scores=[[[("P", -0.2), ("N", -1.0)]], [[("P", -0.1), ("N", -2.0)]], []],
    )

    assert alone == ["positive"]
    assert mixed == ["positive", "positive", "positive"]
    assert permuted == ["positive", "positive", "positive"]


def test_text_fallback_is_preserved_without_scores() -> None:
    """Text-only outputs continue to use the generated label."""
    labels, output = _extract(sequences=["negative"], scores=None)

    assert labels == ["negative"]
    assert output.failed_instances == []
