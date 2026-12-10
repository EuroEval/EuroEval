"""Tests for IFEval word-count constraints."""

from copy import copy
from pathlib import Path
from typing import cast
from unittest.mock import patch

import pytest
from datasets import Dataset

from euroeval.data_models import BenchmarkConfig, DatasetConfig
from euroeval.exceptions import InvalidBenchmark
from euroeval.languages import ENGLISH, FRENCH
from euroeval.metrics.ifeval.constraints import check_number_words
from euroeval.metrics.ifeval.metric import IFEvalInstructionAccuracy
from euroeval.metrics.ifeval.word_counting import WordCountMode, count_words
from euroeval.task_group_utils.text_to_text import compute_metrics
from euroeval.types import Labels, Predictions


def test_english_compatibility_mode_preserves_original_tokenizer() -> None:
    """Canonical tokenizer counts and rejects non-English input."""
    assert count_words(text="can't 3.14 nai\u0308ve", mode="ifeval_en") == 6
    assert count_words("can't", mode="multilingual") == 1
    with pytest.raises(InvalidBenchmark):
        count_words("你好", language="zh", mode="ifeval_en")
    with pytest.raises(InvalidBenchmark):
        count_words("hello", mode=cast(WordCountMode, "unknown"))
    with pytest.raises(InvalidBenchmark):
        IFEvalInstructionAccuracy(word_count_mode=cast(WordCountMode, "unknown"))


def test_english_mode_rejects_non_english_before_blank_or_download(
    dataset_config: DatasetConfig, benchmark_config: BenchmarkConfig
) -> None:
    """Explicit English mode rejects invalid datasets before provisioning NLTK."""
    metric = IFEvalInstructionAccuracy(word_count_mode="ifeval_en")
    french_config = copy(dataset_config)
    french_config.languages = [FRENCH]
    with patch(
        "euroeval.metrics.ifeval.metric.ensure_nltk_packages",
        side_effect=AssertionError("NLTK provisioning must not run"),
    ):
        with pytest.raises(InvalidBenchmark):
            metric(
                predictions=[""],
                references=[{"instruction_id_list": [], "kwargs": []}],
                dataset=Dataset.from_dict({"text": [""]}),
                dataset_config=french_config,
                benchmark_config=benchmark_config,
            )


@pytest.mark.parametrize(
    ("relation", "expected"), [("less than", 1.0), ("at least", 0.0)]
)
def test_instruction_accuracy_ignores_punctuation(
    relation: str,
    expected: float,
    dataset_config: DatasetConfig,
    benchmark_config: BenchmarkConfig,
) -> None:
    """The metric excludes punctuation when evaluating word-count constraints.

    Args:
        relation: The word-count relation applied to the response.
        expected: The expected instruction accuracy.
        dataset_config: The dataset configuration used by the metric.
        benchmark_config: The benchmark configuration used by the metric.
    """
    metric = IFEvalInstructionAccuracy()
    reference = {
        "instruction_id_list": ["length_constraints:number_words"],
        "kwargs": [{"num_words": 3, "relation": relation}],
    }

    with patch(
        "euroeval.metrics.ifeval.metric.ensure_nltk_packages",
        return_value=Path(benchmark_config.cache_dir) / "nltk_data",
    ):
        result = metric(
            predictions=["one, two."],
            references=[reference],
            dataset=Dataset.from_dict({"text": ["one, two."]}),
            dataset_config=dataset_config,
            benchmark_config=benchmark_config,
        )

    assert result == expected


@pytest.mark.parametrize("prediction", ["", " \t\n"])
def test_instruction_accuracy_rejects_empty_predictions(
    prediction: str, dataset_config: DatasetConfig, benchmark_config: BenchmarkConfig
) -> None:
    """The metric rejects empty responses despite their zero word count.

    Args:
        prediction: The empty response passed to the metric.
        dataset_config: The dataset configuration used by the metric.
        benchmark_config: The benchmark configuration used by the metric.
    """
    metric = IFEvalInstructionAccuracy()
    reference = {
        "instruction_id_list": ["length_constraints:number_words"],
        "kwargs": [{"num_words": 1, "relation": "less than"}],
    }

    with patch(
        "euroeval.metrics.ifeval.metric.ensure_nltk_packages",
        return_value=Path(benchmark_config.cache_dir) / "nltk_data",
    ):
        result = metric(
            predictions=[prediction],
            references=[reference],
            dataset=Dataset.from_dict({"text": ["one, two."]}),
            dataset_config=dataset_config,
            benchmark_config=benchmark_config,
        )

    assert result == 0.0


def test_metric_modes_have_distinct_scored_names_and_results(
    dataset_config: DatasetConfig, benchmark_config: BenchmarkConfig
) -> None:
    """The two word-count conventions produce distinguishable metric results."""
    multilingual = IFEvalInstructionAccuracy()
    canonical = IFEvalInstructionAccuracy(word_count_mode="ifeval_en")
    config = copy(dataset_config)
    config.task = copy(dataset_config.task)
    config.languages = [ENGLISH]
    labels = [
        {
            "instruction_id_list": ["length_constraints:number_words"],
            "kwargs": [{"num_words": 2, "relation": "at least"}],
        }
    ]
    with patch("euroeval.metrics.ifeval.metric.ensure_nltk_packages"):
        config.task.metrics = [multilingual]
        multilingual_result = compute_metrics(
            model_outputs_and_labels=cast(
                tuple[Predictions, Labels], (["can't"], labels)
            ),
            dataset_config=config,
            benchmark_config=benchmark_config,
            dataset=Dataset.from_dict({"text": ["can't"]}),
        )
        config.task.metrics = [canonical]
        canonical_result = compute_metrics(
            model_outputs_and_labels=cast(
                tuple[Predictions, Labels], (["can't"], labels)
            ),
            dataset_config=config,
            benchmark_config=benchmark_config,
            dataset=Dataset.from_dict({"text": ["can't"]}),
        )
    assert multilingual.name != canonical.name
    assert multilingual_result[multilingual.name] == 0.0
    assert canonical_result[canonical.name] == 1.0


def test_multilingual_word_count_uses_language_specific_segmentation() -> None:
    """Language-specific segmentation counts dictionary-segmented text."""
    assert count_words("你好，世界。", language="zh") == 2
    assert count_words("私は学生です。", language="ja") == 4
    assert count_words("ฉันรักภาษาไทย", language="th") == 4
    assert count_words("L’été arrive.", language="fr") == 2
    assert count_words("one-two") == 2
    assert count_words("can't") == 1
    assert count_words("3.14") == 1
    assert count_words("nai\u0308ve") == 1
    assert count_words("_ … 😀") == 0
    assert count_words("😀 你好，世界。", language="zh") == 2
    assert count_words("col·legi", language="ca") == 1
    assert count_words("п’ять слів", language="uk") == 2
    assert count_words("γειά σου", language="el") == 2
    assert count_words("пет речи", language="sr") == 2


def test_number_words_counts_hyphenated_and_unicode_words() -> None:
    """Word tokens include hyphen-separated and Unicode word characters."""
    assert check_number_words(response="one-two", num_words=2, relation="at least")
    assert check_number_words(
        response="móðir, barn.", num_words=3, relation="less than"
    )


def test_number_words_counts_punctuation_only_as_zero() -> None:
    """Punctuation-only and blank text contain no word tokens."""
    for response in ["...!?", "", " \t\n"]:
        assert check_number_words(response=response, num_words=1, relation="less than")


def test_number_words_ignores_punctuation() -> None:
    """Punctuation does not increase the IFEval word count."""
    assert check_number_words(response="one, two.", num_words=3, relation="less than")


def test_number_words_preserves_threshold_relations() -> None:
    """Strict and inclusive count boundaries retain their meaning."""
    assert not check_number_words(response="one two", num_words=2, relation="less than")
    assert check_number_words(response="one two", num_words=2, relation="at least")
