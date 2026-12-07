"""Tests for the FoBlimp translation-preference benchmark."""

import pytest
from datasets import Dataset

from src.euroeval.dataset_configs.faroese import FOBLIMP_CONFIG
from src.euroeval.enums import ModelType, TaskGroup
from src.euroeval.metrics import accuracy_metric, mcc_metric
from src.euroeval.tasks import TRANSLATION_PREFERENCE
from src.scripts.dataset_creation.create_foblimp_translation_preferences import (
    process_dataset,
)


def test_process_dataset_preserves_rows_and_groups_repeated_candidates() -> None:
    """All rows are retained and connected candidate text cannot cross splits."""
    source = Dataset.from_list(
        [
            {"correct_text": "one", "wrong_text": "two"},
            {"correct_text": "three", "wrong_text": " one "},
            {"correct_text": "four", "wrong_text": "five"},
            {"correct_text": "six", "wrong_text": "seven"},
            {"correct_text": "one", "wrong_text": "two"},
        ]
    )

    splits = process_dataset(source=source, train_size=3)
    repeated = process_dataset(source=source, train_size=3)
    assert {name: split.to_list() for name, split in splits.items()} == {
        name: split.to_list() for name, split in repeated.items()
    }
    train, test = splits["train"].to_list(), splits["test"].to_list()

    assert len(train) == 3
    assert len(train) + len(test) == len(source)
    assert {row["pair_id"] for row in train + test} == set(range(len(source)))
    train_ids = {row["pair_id"] for row in train}
    test_ids = {row["pair_id"] for row in test}
    assert {0, 1, 4} <= train_ids or {0, 1, 4} <= test_ids
    assert train_ids | test_ids == set(range(5))
    train_candidates = {
        line[3:].strip()
        for row in train
        for line in row["text"].splitlines()
        if line.startswith(("a. ", "b. "))
    }
    test_candidates = {
        line[3:].strip()
        for row in test
        for line in row["text"].splitlines()
        if line.startswith(("a. ", "b. "))
    }
    assert not train_candidates & test_candidates
    for row in train + test:
        assert row["text"].count("\na. ") == 1
        assert row["text"].count("\nb. ") == 1
        assert row["label"] in {"a", "b"}
        correct = source[row["pair_id"]]["correct_text"]
        selected = next(
            line[3:]
            for line in row["text"].splitlines()
            if line.startswith(f"{row['label']}. ")
        )
        assert selected == correct


def test_process_dataset_rejects_malformed_candidates() -> None:
    """Invalid candidate pairs fail with a domain-level validation error."""
    for row in (
        {"correct_text": " ", "wrong_text": "translation"},
        {"correct_text": None, "wrong_text": "translation"},
        {"correct_text": "translation"},
        {"correct_text": "same", "wrong_text": " same "},
    ):
        with pytest.raises(ValueError):
            process_dataset(
                source=Dataset.from_list(
                    [row, {"correct_text": "valid", "wrong_text": "other"}]
                ),
                train_size=1,
            )


def test_translation_preference_uses_few_shot_classification_metrics() -> None:
    """The task exposes the intended supervised preference workflow."""
    config = FOBLIMP_CONFIG

    assert config.name == "foblimp"
    assert config.source == "EuroEval/foblimp"
    assert config.task is TRANSLATION_PREFERENCE
    assert config.train_split == "train"
    assert config.val_split is None
    assert config.bootstrap_samples is False
    assert not TRANSLATION_PREFERENCE.requires_zero_shot
    assert TRANSLATION_PREFERENCE.default_num_few_shot_examples == 5
    assert TRANSLATION_PREFERENCE.uses_logprobs is True
    assert TRANSLATION_PREFERENCE.default_labels == ["a", "b"]
    assert TRANSLATION_PREFERENCE.metrics == [mcc_metric, accuracy_metric]
    assert TRANSLATION_PREFERENCE.default_allowed_model_types == [ModelType.GENERATIVE]
    assert TRANSLATION_PREFERENCE.task_group is TaskGroup.MULTIPLE_CHOICE_CLASSIFICATION
