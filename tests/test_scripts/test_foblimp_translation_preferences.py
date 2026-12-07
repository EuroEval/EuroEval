"""Tests for the FoBlimp translation-preference benchmark."""

import pytest
from datasets import Dataset

from src.euroeval.dataset_configs.faroese import FOBLIMP_TRANSLATION_PREFERENCES_CONFIG
from src.euroeval.enums import ModelType, TaskGroup
from src.euroeval.metrics import accuracy_metric
from src.euroeval.tasks import TRANSLATION_PREFERENCE
from src.scripts.dataset_creation.create_foblimp_translation_preferences import (
    process_dataset,
)


def test_process_dataset_preserves_candidates_and_reproducibly_aligns_labels() -> None:
    """Both translations, Unicode, and repeated pairs survive conversion."""
    repeated_pair = {
        "correct_text": "Týðing á føroyskum",
        "wrong_text": "Ein verri týðing",
    }
    source = Dataset.from_list([repeated_pair, repeated_pair])

    converted = process_dataset(source=source)
    converted_again = process_dataset(source=source)

    assert converted.to_list() == converted_again.to_list()
    assert len(converted) == 2
    for row in converted:
        assert "Hvør týðing er best?" in row["text"]
        assert "Týðing á føroyskum" in row["text"]
        assert "Ein verri týðing" in row["text"]
        assert row["text"].count("\na. ") == 1
        assert row["text"].count("\nb. ") == 1
        assert row["text"].splitlines()[-2].startswith("a. ")
        assert row["text"].splitlines()[-1].startswith("b. ")
        assert (
            row["text"]
            .splitlines()[{"a": -2, "b": -1}[row["label"]]]
            .endswith("Týðing á føroyskum")
        )


@pytest.mark.parametrize(
    "row",
    [
        {"correct_text": " ", "wrong_text": "translation"},
        {"correct_text": None, "wrong_text": "translation"},
        {"correct_text": "translation"},
        {"correct_text": "same", "wrong_text": "same"},
    ],
)
def test_process_dataset_rejects_malformed_candidates(row: dict[str, object]) -> None:
    """Invalid candidate pairs fail with a domain-level validation error."""
    with pytest.raises(ValueError):
        process_dataset(source=Dataset.from_list([row]))


def test_translation_preference_is_discoverable_and_zero_shot_eligible() -> None:
    """The public task configuration supports its intended benchmark workflow."""
    config = FOBLIMP_TRANSLATION_PREFERENCES_CONFIG

    assert config.task is TRANSLATION_PREFERENCE
    assert config.task.task_group is TaskGroup.MULTIPLE_CHOICE_CLASSIFICATION
    assert config.train_split is None
    assert config.val_split is None
    assert config.bootstrap_samples is False
    assert TRANSLATION_PREFERENCE.requires_zero_shot is True
    assert TRANSLATION_PREFERENCE.uses_logprobs is True
    assert TRANSLATION_PREFERENCE.default_labels == ["a", "b"]
    assert TRANSLATION_PREFERENCE.metrics == [accuracy_metric]
    assert TRANSLATION_PREFERENCE.default_allowed_model_types == [ModelType.GENERATIVE]
    assert config.prompt_template
