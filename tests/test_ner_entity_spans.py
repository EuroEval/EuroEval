"""Regression tests for generated named-entity token spans."""

from euroeval.data_models import DatasetConfig, GenerativeModelOutput
from euroeval.languages import DANISH
from euroeval.task_group_utils.token_classification import (
    extract_labels_from_generation,
    serialise_ner_tags,
)
from euroeval.tasks import TOKEN_CLASSIFICATION


def test_empty_and_malformed_entity_payloads_preserve_output_contract() -> None:
    """Empty entity lists are harmless and malformed JSON is recorded."""
    dataset_config = DatasetConfig(
        task=TOKEN_CLASSIFICATION,
        languages=[DANISH],
        prompt_label_mapping={"b-per": "person", "i-per": "person"},
    )
    model_output = GenerativeModelOutput(sequences=['{"person": []}', "not JSON"])

    result = extract_labels_from_generation(
        input_batch={"tokens": [["Ann"], ["Ann"]]},
        model_output=model_output,
        dataset_config=dataset_config,
    )

    assert result == [["o"], ["o"]]
    assert [failure["sample_index"] for failure in model_output.failed_instances] == [1]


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


def test_entity_matches_only_a_complete_contiguous_token_sequence() -> None:
    """Multi-token entities must be contiguous and preserve BIO boundaries."""
    dataset_config = DatasetConfig(
        task=TOKEN_CLASSIFICATION,
        languages=[DANISH],
        prompt_label_mapping={"b-per": "person", "i-per": "person"},
    )
    model_output = GenerativeModelOutput(
        sequences=['{"person": ["North Bank", "North Bank"]}']
    )

    result = extract_labels_from_generation(
        input_batch={"tokens": [["North", "x", "Bank", "North", "Bank"]]},
        model_output=model_output,
        dataset_config=dataset_config,
    )

    assert result == [["o", "o", "o", "b-per", "i-per"]]


def test_longer_cross_type_entity_wins_over_overlapping_short_entity() -> None:
    """Candidate spans from different entity types are resolved together."""
    dataset_config = DatasetConfig(
        task=TOKEN_CLASSIFICATION,
        languages=[DANISH],
        prompt_label_mapping={
            "b-per": "person",
            "i-per": "person",
            "b-org": "organisation",
            "i-org": "organisation",
        },
    )
    model_output = GenerativeModelOutput(
        sequences=['{"person": ["Ann"], "organisation": ["Ann Smith"]}']
    )

    result = extract_labels_from_generation(
        input_batch={"tokens": [["Ann", "Ann", "Smith"]]},
        model_output=model_output,
        dataset_config=dataset_config,
    )

    assert result == [["b-per", "b-org", "i-org"]]


def test_longer_same_type_entity_wins_over_overlapping_short_entity() -> None:
    """A complete longer entity retains its full BIO span."""
    dataset_config = DatasetConfig(
        task=TOKEN_CLASSIFICATION,
        languages=[DANISH],
        prompt_label_mapping={"b-per": "person", "i-per": "person"},
    )
    model_output = GenerativeModelOutput(sequences=['{"person": ["Ann", "Ann Smith"]}'])

    result = extract_labels_from_generation(
        input_batch={"tokens": [["Ann", "Ann", "Smith"]]},
        model_output=model_output,
        dataset_config=dataset_config,
    )

    assert result == [["b-per", "b-per", "i-per"]]


def test_overlapping_entity_candidates_keep_the_first_span() -> None:
    """Earlier entity candidates retain overlapping token labels."""
    dataset_config = DatasetConfig(
        task=TOKEN_CLASSIFICATION,
        languages=[DANISH],
        prompt_label_mapping={"b-per": "person", "i-per": "person"},
    )
    model_output = GenerativeModelOutput(
        sequences=['{"person": ["New York", "York City"]}']
    )

    result = extract_labels_from_generation(
        input_batch={"tokens": [["New", "York", "City"]]},
        model_output=model_output,
        dataset_config=dataset_config,
    )

    assert result == [["b-per", "i-per", "o"]]


def test_repeated_mentions_keep_separate_beginning_tags() -> None:
    """Each repeated exact mention is labelled as a separate entity span."""
    dataset_config = DatasetConfig(
        task=TOKEN_CLASSIFICATION,
        languages=[DANISH],
        prompt_label_mapping={"b-per": "person", "i-per": "person"},
    )
    model_output = GenerativeModelOutput(sequences=['{"person": ["Ann"]}'])

    result = extract_labels_from_generation(
        input_batch={"tokens": [["Ann", "Ann"]]},
        model_output=model_output,
        dataset_config=dataset_config,
    )

    assert result == [["b-per", "b-per"]]


def test_unambiguous_serialised_gold_round_trips_to_token_labels() -> None:
    """Canonical serialisation is recovered for an unambiguous entity span."""
    dataset_config = DatasetConfig(
        task=TOKEN_CLASSIFICATION,
        languages=[DANISH],
        prompt_label_mapping={"b-per": "person", "i-per": "person"},
    )
    tokens = ["North", "Bank", "visited", "Ann"]
    labels = ["b-per", "i-per", "o", "b-per"]
    model_output = GenerativeModelOutput(
        sequences=[
            serialise_ner_tags(
                tokens=tokens,
                labels=labels,
                prompt_label_mapping=dataset_config.prompt_label_mapping,
            )
        ]
    )

    result = extract_labels_from_generation(
        input_batch={"tokens": [tokens]},
        model_output=model_output,
        dataset_config=dataset_config,
    )

    assert result == [labels]
