"""Regression tests for generated named-entity token spans."""

from euroeval.data_models import DatasetConfig, GenerativeModelOutput
from euroeval.languages import DANISH
from euroeval.task_group_utils.token_classification import (
    extract_labels_from_generation,
)
from euroeval.tasks import TOKEN_CLASSIFICATION


def test_entity_does_not_match_a_token_containing_its_surface() -> None:
    """An entity must match a complete token, not a token substring."""
    dataset_config = DatasetConfig(
        task=TOKEN_CLASSIFICATION,
        languages=[DANISH],
        prompt_label_mapping={"b-per": "person", "i-per": "person"},
    )
    model_output = GenerativeModelOutput(sequences=['{"person": ["Ann"]}'])

    result = extract_labels_from_generation(
        input_batch={"tokens": [["Annabelle", "Ann"]]},
        model_output=model_output,
        dataset_config=dataset_config,
    )

    assert result == [["o", "b-per"]]
