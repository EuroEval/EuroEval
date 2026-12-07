"""Tests for the FoBlimp translation-preference conversion."""

import pytest
from datasets import Dataset

from src.euroeval.dataset_configs.faroese import FOBLIMP_TRANSLATION_PREFERENCES_CONFIG
from src.euroeval.enums import ModelType
from src.euroeval.metrics import accuracy_metric
from src.euroeval.tasks import TRANSLATION_PREFERENCE
from src.scripts.dataset_creation.create_foblimp_translation_preferences import (
    process_dataset,
)


def test_process_dataset_preserves_pairs_and_aligns_randomized_labels() -> None:
    """Every correct translation remains paired with its label."""
    source = Dataset.from_list(
        [
            {"correct_text": f"correct {index}", "wrong_text": f"wrong {index}"}
            for index in range(680)
        ]
    )

    processed = process_dataset(source=source)

    assert len(processed) == 680
    for index, row in enumerate(processed):
        expected_correct = f"correct {index}"
        options = row["text"].split("\n")
        assert row["pair_id"] == index
        assert row["label"] in {"a", "b"}
        assert f"{row['label']}. {expected_correct}" in options
        assert len(options) == 2


def test_process_dataset_rejects_malformed_candidates() -> None:
    """Identical candidates are rejected."""
    source = Dataset.from_list(
        [
            {
                "correct_text": "same" if index == 0 else f"correct {index}",
                "wrong_text": "same" if index == 0 else f"wrong {index}",
            }
            for index in range(680)
        ]
    )

    with pytest.raises(ValueError):
        process_dataset(source=source)


def test_translation_preference_config_is_zero_shot_test_only() -> None:
    """The Faroese config matches task and split eligibility."""
    config = FOBLIMP_TRANSLATION_PREFERENCES_CONFIG

    assert config.task is TRANSLATION_PREFERENCE
    assert config.train_split is None
    assert config.val_split is None
    assert config.bootstrap_samples is False
    assert TRANSLATION_PREFERENCE.requires_zero_shot is True
    assert TRANSLATION_PREFERENCE.default_labels == ["a", "b"]
    assert TRANSLATION_PREFERENCE.metrics == [accuracy_metric]
    assert TRANSLATION_PREFERENCE.default_allowed_model_types == [ModelType.GENERATIVE]
    assert config.prompt_template
