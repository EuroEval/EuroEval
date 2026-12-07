"""Tests for the FoBLiMP-MultiBLiMP converter."""

import pytest
from datasets import Dataset

from src.scripts.dataset_creation.create_foblimp_multiblimp import process_dataset


def test_process_dataset_preserves_pairs_and_correct_choice_alignment() -> None:
    """Keep every pair, including repeated sentences, with aligned answer labels."""
    rows = [
        {"correct_text": "correct one", "wrong_text": "wrong one"},
        {"correct_text": "correct two", "wrong_text": "wrong two"},
    ] * 116
    converted = process_dataset(source=Dataset.from_list(rows))

    assert len(converted) == 232
    assert converted["pair_id"] == [str(index) for index in range(232)]
    observed_orders = set()
    for row in converted:
        choices = row["text"].splitlines()[-2:]
        correct = "correct one" if int(row["pair_id"]) % 2 == 0 else "correct two"
        assert row["label"] in {"a", "b"}
        assert choices["ab".index(row["label"])].endswith(correct)
        observed_orders.add(row["label"])
    assert observed_orders == {"a", "b"}


def test_process_dataset_rejects_incomplete_split() -> None:
    """Require the entire upstream MultiBLiMP set rather than a partial fixture."""
    source = Dataset.from_list([{"correct_text": "right", "wrong_text": "wrong"}])

    with pytest.raises(ValueError):
        process_dataset(source=source)


def test_process_dataset_rejects_malformed_pairs() -> None:
    """Reject empty, non-string, and identical sentences in otherwise valid input."""
    malformed = [
        {"correct_text": "", "wrong_text": "wrong"},
        {"correct_text": 1, "wrong_text": "wrong"},
        {"correct_text": "same", "wrong_text": "same"},
    ]
    source = Dataset.from_list(
        malformed + [{"correct_text": "right", "wrong_text": "wrong"}] * 229
    )

    with pytest.raises(ValueError):
        process_dataset(source=source)
