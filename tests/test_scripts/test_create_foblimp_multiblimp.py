"""Tests for the FoBLiMP-MultiBLiMP converter."""

import pytest
from datasets import Dataset

from src.scripts.dataset_creation.create_foblimp_multiblimp import process_dataset


def test_process_dataset_preserves_pairs_and_correct_choice_alignment() -> None:
    """Keep pairs and align the answer with its sentence after shuffling."""
    rows = [
        {"correct_text": "correct one", "wrong_text": "wrong one"},
        {"correct_text": "correct two", "wrong_text": "wrong two"},
    ]
    converted = process_dataset(source=Dataset.from_list(rows))

    assert len(converted) == 2
    assert converted["pair_id"] == ["0", "1"]
    for index, row in enumerate(converted):
        choices = row["text"].splitlines()[-2:]
        correct = f"correct {['one', 'two'][index]}"
        assert choices["ab".index(row["label"])].endswith(correct)


def test_process_dataset_rejects_malformed_pairs() -> None:
    """Reject malformed sentence pairs and source rows without required columns."""
    malformed_rows = [
        {"correct_text": "", "wrong_text": "wrong"},
        {"correct_text": "  ", "wrong_text": "wrong"},
        {"correct_text": None, "wrong_text": "wrong"},
        {"correct_text": 1, "wrong_text": "wrong"},
        {"correct_text": "same", "wrong_text": "same"},
    ]
    for row in malformed_rows:
        with pytest.raises(ValueError):
            process_dataset(source=Dataset.from_list([row]))

    with pytest.raises(ValueError):
        process_dataset(source=Dataset.from_dict({"correct_text": ["right"]}))
