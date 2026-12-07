"""Tests for IFEval word-count constraints."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from datasets import Dataset

from euroeval.metrics.ifeval.constraints import check_number_words
from euroeval.metrics.ifeval.metric import IFEvalInstructionAccuracy


def test_instruction_accuracy_ignores_punctuation() -> None:
    """The public metric applies canonical word counting to predictions."""
    metric = IFEvalInstructionAccuracy()
    benchmark_config = SimpleNamespace(cache_dir=Path("/tmp"))
    reference = {
        "instruction_id_list": ["length_constraints:number_words"],
        "kwargs": [{"num_words": 3, "relation": "less than"}],
    }

    with patch(
        "euroeval.metrics.ifeval.metric.ensure_nltk_packages",
        return_value=Path("/tmp/nltk_data"),
    ):
        result = metric(
            predictions=["one, two."],
            references=[reference],
            dataset=Dataset.from_dict({}),
            dataset_config=None,
            benchmark_config=benchmark_config,
        )

    assert result == 1.0


def test_instruction_accuracy_rejects_empty_predictions() -> None:
    """The metric continues to reject blank responses despite zero words."""
    metric = IFEvalInstructionAccuracy()
    benchmark_config = SimpleNamespace(cache_dir=Path("/tmp"))
    reference = {
        "instruction_id_list": ["length_constraints:number_words"],
        "kwargs": [{"num_words": 1, "relation": "less than"}],
    }

    with patch(
        "euroeval.metrics.ifeval.metric.ensure_nltk_packages",
        return_value=Path("/tmp/nltk_data"),
    ):
        result = metric(
            predictions=["   "],
            references=[reference],
            dataset=Dataset.from_dict({}),
            dataset_config=None,
            benchmark_config=benchmark_config,
        )

    assert result == 0.0


def test_number_words_counts_hyphenated_and_unicode_words() -> None:
    """Word tokens include hyphen-separated and Unicode word characters."""
    assert check_number_words(
        response="one-two módìr, barn.", num_words=4, relation="less than"
    )


def test_number_words_counts_punctuation_only_as_zero() -> None:
    """Punctuation-only text contains no word tokens."""
    assert check_number_words(response="...!?", num_words=1, relation="less than")


def test_number_words_ignores_punctuation() -> None:
    """Punctuation does not increase the IFEval word count."""
    assert check_number_words(response="one, two.", num_words=3, relation="less than")


def test_number_words_preserves_threshold_relations() -> None:
    """Strict and inclusive count boundaries retain their meaning."""
    assert not check_number_words(response="one two", num_words=2, relation="less than")
    assert check_number_words(response="one two", num_words=2, relation="at least")
