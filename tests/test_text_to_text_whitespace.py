"""Tests for boundary-whitespace normalisation in text-to-text scoring."""

import typing as t
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from datasets.arrow_dataset import Dataset

from euroeval.data_models import BenchmarkConfig, DatasetConfig, Task
from euroeval.dataset_configs.danish import IFEVAL_DA_CONFIG
from euroeval.languages import CZECH
from euroeval.task_group_utils.text_to_text import compute_metrics
from euroeval.tasks import GEC, SIMPL, SUMM, TRANSLATION
from euroeval.types import Labels


def test_gec_exact_match_ignores_boundary_whitespace() -> None:
    """GEC exact match treats edge whitespace as transport formatting."""
    dataset_config = DatasetConfig(
        task=GEC, languages=[CZECH], name="gec", source="local"
    )

    scores = compute_metrics(
        model_outputs_and_labels=(["\u00a0správně \n"], ["\n\u00a0správně \u00a0"]),
        dataset_config=dataset_config,
        benchmark_config=t.cast(BenchmarkConfig, object()),
        dataset=t.cast(Dataset, object()),
    )

    assert scores["exact_match"] == 1.0


def test_gec_normalization_preserves_interior_and_empty_answer_differences() -> None:
    """Whitespace normalization does not erase textual edits or empty mismatches."""
    dataset_config = DatasetConfig(
        task=GEC, languages=[CZECH], name="gec", source="local"
    )
    scores = compute_metrics(
        model_outputs_and_labels=(
            ["správ ně", "neprávně", "answer"],
            ["správně", "neprávně", ""],
        ),
        dataset_config=dataset_config,
        benchmark_config=t.cast(BenchmarkConfig, object()),
        dataset=t.cast(Dataset, object()),
    )

    assert scores["exact_match"] == 1 / 3


def test_ifeval_structured_references_survive_text_normalisation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Text normalisation preserves structured IFEval labels for real scoring.

    Args:
        monkeypatch:
            Prevents downloading unrelated NLTK resources during the test.
    """
    monkeypatch.setattr(
        "euroeval.metrics.ifeval.metric.ensure_nltk_packages", lambda _: None
    )
    scores = compute_metrics(
        model_outputs_and_labels=(
            ["  CAPS  "],
            t.cast(
                Labels,
                [
                    {
                        "instruction_id_list": ["change_case:capital_letters"],
                        "kwargs": [{}],
                    }
                ],
            ),
        ),
        dataset_config=deepcopy(IFEVAL_DA_CONFIG),
        benchmark_config=t.cast(
            BenchmarkConfig, SimpleNamespace(cache_dir=Path("/tmp"))
        ),
        dataset=t.cast(Dataset, object()),
    )

    assert scores["instruction_accuracy"] == 1.0


@pytest.mark.parametrize(
    "task",
    [TRANSLATION, SUMM, SIMPL],
    ids=["translation", "summarisation", "simplification"],
)
def test_text_to_text_exact_match_ignores_boundary_whitespace(task: Task) -> None:
    """Text tasks treat Unicode boundary whitespace as formatting.

    Args:
        task:
            Text-to-text task whose scoring interface is exercised.
    """
    text_task = deepcopy(task)
    text_task.metrics = GEC.metrics
    dataset_config = DatasetConfig(
        task=text_task, languages=[CZECH], name=task.name, source="local"
    )
    scores = compute_metrics(
        model_outputs_and_labels=(["\u00a0answer \n"], ["\nanswer\u00a0"]),
        dataset_config=dataset_config,
        benchmark_config=t.cast(BenchmarkConfig, object()),
        dataset=t.cast(Dataset, object()),
    )

    assert scores[GEC.metrics[0].name] == 1.0


@pytest.fixture(autouse=True)
def use_offline_exact_match(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use an offline metric without changing other tests' scoring.

    Args:
        monkeypatch:
            Fixture restoring the original metric after each test.
    """
    monkeypatch.setattr(GEC.metrics[0], "metric", ExactMatchMetric())


class ExactMatchMetric:
    """Offline exact-match adapter for the Hugging Face metric contract."""

    def compute(
        self, predictions: list[str], references: list[str]
    ) -> dict[str, float]:
        """Return the mean literal exact-match score.

        Args:
            predictions:
                Predicted strings supplied to the metric.
            references:
                Reference strings supplied to the metric.

        Returns:
            The fraction of identical prediction/reference pairs.
        """
        score = sum(
            prediction == reference
            for prediction, reference in zip(predictions, references, strict=True)
        ) / len(predictions)
        return {"exact_match": score}
