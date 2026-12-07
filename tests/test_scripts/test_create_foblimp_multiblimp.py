"""Tests for the FoBLiMP-MultiBLiMP converter and evaluation protocol."""

import pytest
from datasets import Dataset

from src.euroeval.dataset_configs.faroese import FOBLIMP_MULTIBLIMP_CONFIG
from src.scripts.dataset_creation.create_foblimp_multiblimp import process_dataset


def test_agreement_configuration_preserves_the_zero_shot_protocol() -> None:
    """Evaluate the fixed agreement set without few-shot examples or resampling."""
    config = FOBLIMP_MULTIBLIMP_CONFIG
    assert config.unofficial
    assert config.train_split is None
    assert config.val_split is None
    assert not config.bootstrap_samples
    assert config.num_few_shot_examples == 0
    assert config.task.requires_zero_shot
    assert config.task.uses_logprobs
    assert config.labels == ["a", "b"]


def test_process_dataset_preserves_pairs_and_correct_choice_alignment() -> None:
    """Keep repeated pairs with stable identifiers and position-aligned labels."""
    rows = [
        {"correct_text": "correct one", "wrong_text": "wrong one"},
        {"correct_text": "correct two", "wrong_text": "wrong two"},
    ] * 116
    source = Dataset.from_list(rows)
    converted = process_dataset(source=source)

    assert converted.to_list() == process_dataset(source=source).to_list()
    assert len(converted) == len(rows)
    assert converted["pair_id"] == [str(index) for index in range(len(rows))]
    for index, row in enumerate(converted):
        choices = [choice[3:] for choice in row["text"].splitlines()[-2:]]
        assert choices["ab".index(row["label"])] == rows[index]["correct_text"]
        assert set(choices) == set(rows[index].values())
    assert set(converted["label"]) == {"a", "b"}
    assert len(process_dataset(source=source.select(indices=[0]))) == 1


@pytest.mark.parametrize(
    "row",
    [
        {"correct_text": "", "wrong_text": "wrong"},
        {"correct_text": "  ", "wrong_text": "wrong"},
        {"correct_text": None, "wrong_text": "wrong"},
        {"correct_text": 1, "wrong_text": "wrong"},
        {"correct_text": "right", "wrong_text": ""},
        {"correct_text": "right", "wrong_text": None},
        {"correct_text": "same", "wrong_text": "same"},
        {"correct_text": "right"},
        {"wrong_text": "wrong"},
    ],
)
def test_process_dataset_rejects_malformed_pairs(
    row: dict[str, str | int | None],
) -> None:
    """Reject each malformed pair using an independently constructible source.

    Args:
        row: An invalid source row.
    """
    source = Dataset.from_list([row])
    with pytest.raises(ValueError):
        process_dataset(source=source)
