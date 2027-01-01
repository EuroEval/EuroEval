"""Tests for the `task_group_utils.token_classification` module."""

import json

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast

from euroeval.task_group_utils.token_classification import (
    serialise_ner_tags,
    serialised_ner_content_length,
    tokenize_and_align_labels,
)


class TestSerialiseNerTags:
    """Tests for `serialise_ner_tags`."""

    prompt_label_mapping = {
        "b-per": "person",
        "i-per": "person",
        "b-loc": "place",
        "i-loc": "place",
        "o": "ingen",
    }

    def test_includes_all_labels_even_when_empty(self) -> None:
        """Every prompt label appears, with an empty list when no entity is tagged."""
        result = serialise_ner_tags(
            tokens=["hello", "world"],
            labels=["o", "o"],
            prompt_label_mapping=self.prompt_label_mapping,
        )
        assert json.loads(result) == {"person": [], "place": [], "ingen": []}

    def test_serialises_entities_as_json(self) -> None:
        """Tagged tokens are grouped by localised label into a JSON object string."""
        tokens = ["John", "Doe", "visited", "New", "York"]
        labels = ["b-per", "i-per", "o", "b-loc", "i-loc"]
        result = serialise_ner_tags(
            tokens=tokens, labels=labels, prompt_label_mapping=self.prompt_label_mapping
        )
        assert json.loads(result) == {
            "person": ["John Doe"],
            "place": ["New York"],
            "ingen": [],
        }

    def test_unknown_tag_is_ignored(self) -> None:
        """Tags absent from the mapping are skipped rather than raising."""
        result = serialise_ner_tags(
            tokens=["foo", "bar"],
            labels=["b-misc", "o"],
            prompt_label_mapping=self.prompt_label_mapping,
        )
        assert json.loads(result) == {"person": [], "place": [], "ingen": []}


class TestSerialisedNerContentLength:
    """Tests for `serialised_ner_content_length`."""

    prompt_label_mapping = {
        "b-per": "person",
        "i-per": "person",
        "b-loc": "place",
        "o": "ingen",
    }

    def test_counts_only_entity_characters(self) -> None:
        """The length sums the entity strings, excluding the JSON scaffolding."""
        serialised = serialise_ner_tags(
            tokens=["John", "Doe", "visited", "Paris"],
            labels=["b-per", "i-per", "o", "b-loc"],
            prompt_label_mapping=self.prompt_label_mapping,
        )
        # "John Doe" (8) + "Paris" (5) = 13, regardless of the much longer JSON string.
        assert serialised_ner_content_length(serialised) == 13
        assert len(serialised) > 13

    def test_zero_when_no_entities(self) -> None:
        """An answer with no tagged entities has zero content characters."""
        serialised = serialise_ner_tags(
            tokens=["hello", "world"],
            labels=["o", "o"],
            prompt_label_mapping=self.prompt_label_mapping,
        )
        assert serialised_ner_content_length(serialised) == 0


class TestTokenizeAndAlignLabels:
    """Tests for `tokenize_and_align_labels`."""

    def test_preserves_dynamic_sequence_lengths(self) -> None:
        """Short sequences are not statically padded to the longest batch example."""
        tokeniser = self._build_tokeniser()
        examples = {
            "tokens": [["John"], ["John", "visited", "New", "York", "yesterday"]],
            "labels": [["b-per"], ["b-per", "o", "b-loc", "i-loc", "o"]],
        }
        label2id = {"o": 0, "b-per": 1, "b-loc": 2, "i-loc": 3}

        encoded = tokenize_and_align_labels(
            examples=examples,
            tokeniser=tokeniser,  # ty: ignore[invalid-argument-type]
            label2id=label2id,
        )

        assert len(encoded["input_ids"][0]) == 1
        assert len(encoded["input_ids"][1]) == 5
        assert encoded["labels"] == [[1], [1, 0, 2, 3, 0]]

    def _build_tokeniser(self) -> PreTrainedTokenizerFast:
        """Build a minimal fast WordLevel tokeniser for NER alignment tests.

        Returns:
            A fast WordLevel tokeniser.
        """
        vocab = {
            "[PAD]": 0,
            "[UNK]": 1,
            "John": 2,
            "visited": 3,
            "New": 4,
            "York": 5,
            "yesterday": 6,
        }
        return PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]")),
            pad_token="[PAD]",
            unk_token="[UNK]",
            model_max_length=64,
        )

    def test_static_padding_fallback_pads_and_masks_labels(self) -> None:
        """Passing `padding=True` preserves static chunk padding with `-100` labels."""
        tokeniser = self._build_tokeniser()
        examples = {
            "tokens": [["John"], ["John", "visited", "New", "York", "yesterday"]],
            "labels": [["b-per"], ["b-per", "o", "b-loc", "i-loc", "o"]],
        }
        label2id = {"o": 0, "b-per": 1, "b-loc": 2, "i-loc": 3}

        encoded = tokenize_and_align_labels(
            examples=examples,
            tokeniser=tokeniser,  # ty: ignore[invalid-argument-type]
            label2id=label2id,
            padding=True,
        )

        assert len(encoded["input_ids"][0]) == 5
        assert len(encoded["input_ids"][1]) == 5
        assert encoded["labels"] == [[1, -100, -100, -100, -100], [1, 0, 2, 3, 0]]
