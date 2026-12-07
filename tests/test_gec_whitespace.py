"""Tests for whitespace normalization in grammatical error correction scoring."""

import typing as t
from copy import deepcopy

import pytest
from datasets.arrow_dataset import Dataset

from euroeval.data_models import BenchmarkConfig, DatasetConfig
from euroeval.languages import CZECH
from euroeval.task_group_utils.text_to_text import compute_metrics
from euroeval.tasks import GEC, TRANSLATION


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


def test_translation_exact_match_ignores_boundary_whitespace() -> None:
    """Translation exact match treats edge whitespace as formatting."""
    translation_task = deepcopy(TRANSLATION)
    translation_task.metrics = GEC.metrics
    dataset_config = DatasetConfig(
        task=translation_task, languages=[CZECH], name="translation", source="local"
    )
    scores = compute_metrics(
        model_outputs_and_labels=([" answer "], ["answer"]),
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
