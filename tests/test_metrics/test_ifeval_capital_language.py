"""Tests for IFEval constraints requiring a language in all capital letters."""

from pathlib import Path
from unittest.mock import patch

import pytest
from datasets import Dataset
from langdetect import DetectorFactory

from euroeval.data_models import BenchmarkConfig, DatasetConfig
from euroeval.metrics.ifeval.metric import IFEvalInstructionAccuracy

RESPONSES = {
    "ca": (
        "La biblioteca del poble obre cada matí, i els veïns hi van a llegir el "
        "diari, a estudiar i a preparar les activitats de la setmana següent."
    ),
    "en": (
        "The village library opens every morning, and the neighbours go there to "
        "read the newspaper, study and plan the activities of the following week."
    ),
    "es": (
        "La biblioteca del pueblo abre cada mañana, y los vecinos van allí a leer "
        "el periódico, a estudiar y a preparar las actividades de la semana."
    ),
    "fr": (
        "La bibliothèque du village ouvre chaque matin, et les habitants y vont "
        "pour lire le journal, étudier et préparer les activités de la semaine."
    ),
}
CAPITAL_CONSTRAINTS = {
    "ca": "ca:change_case:catalan_capital",
    "en": "change_case:english_capital",
    "es": "es:change_case:spanish_capital",
    "fr": "fr:change_case:french_capital",
}


@pytest.mark.parametrize("language", list(RESPONSES))
def test_capital_constraint_rejects_lowercase_letters(
    language: str,
    dataset_config: DatasetConfig,
    benchmark_config: BenchmarkConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A response in the right language is rejected if it has lowercase letters.

    Args:
        language: The language of both the constraint and the response.
        dataset_config: The dataset configuration used by the metric.
        benchmark_config: The benchmark configuration used by the metric.
        monkeypatch: Fixture used to seed the language detection.
    """
    monkeypatch.setattr(DetectorFactory, "seed", 0)
    response = RESPONSES[language]
    for text in (response, response.lower(), response[:-10].upper() + response[-10:]):
        result = _score(
            response=text,
            instruction_id=CAPITAL_CONSTRAINTS[language],
            dataset_config=dataset_config,
            benchmark_config=benchmark_config,
        )
        assert result == 0.0


def _score(
    response: str,
    instruction_id: str,
    dataset_config: DatasetConfig,
    benchmark_config: BenchmarkConfig,
) -> float | None:
    """Score one response against one constraint.

    Args:
        response: The response to score.
        instruction_id: The name of the constraint.
        dataset_config: The dataset configuration used by the metric.
        benchmark_config: The benchmark configuration used by the metric.

    Returns:
        The instruction accuracy of the response.
    """
    with patch(
        "euroeval.metrics.ifeval.metric.ensure_nltk_packages",
        return_value=Path(benchmark_config.cache_dir) / "nltk_data",
    ):
        return IFEvalInstructionAccuracy()(
            predictions=[response],
            references=[{"instruction_id_list": [instruction_id], "kwargs": [{}]}],
            dataset=Dataset.from_dict({"text": [response]}),
            dataset_config=dataset_config,
            benchmark_config=benchmark_config,
        )


@pytest.mark.parametrize("response_language", list(RESPONSES))
@pytest.mark.parametrize("constraint_language", ["ca", "es", "fr"])
def test_capital_constraint_requires_the_right_language(
    constraint_language: str,
    response_language: str,
    dataset_config: DatasetConfig,
    benchmark_config: BenchmarkConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An all-caps response is accepted only in the requested language.

    Args:
        constraint_language: The language that the constraint asks for.
        response_language: The language that the response is written in.
        dataset_config: The dataset configuration used by the metric.
        benchmark_config: The benchmark configuration used by the metric.
        monkeypatch: Fixture used to seed the language detection.
    """
    monkeypatch.setattr(DetectorFactory, "seed", 0)
    result = _score(
        response=RESPONSES[response_language].upper(),
        instruction_id=CAPITAL_CONSTRAINTS[constraint_language],
        dataset_config=dataset_config,
        benchmark_config=benchmark_config,
    )
    assert result == float(response_language == constraint_language)
