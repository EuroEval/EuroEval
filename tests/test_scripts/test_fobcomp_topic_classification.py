"""Tests for the public FoBCoMP dataset processing interface."""

import pytest
from datasets import Dataset

from src.scripts.dataset_creation.create_fobcomp_topic_classification import (
    process_dataset,
)


def test_process_dataset_preserves_pairs_and_aligns_deterministic_choices() -> None:
    """Keep repeated source pairs and attach labels to shuffled topics."""
    article = "Ein grein um eitt evni"
    rows = [
        {
            "correct_text": f"{article} Evnið í hesi grein er kriminalitetur og rættur",
            "wrong_text": f"{article} Evnið í hesi grein er kriminalitetur",
        },
        {
            "correct_text": f"{article} Evnið í hesi grein er búskapur",
            "wrong_text": f"{article} Evnið í hesi grein er mentan",
        },
    ]
    processed = process_dataset(raw_dataset=Dataset.from_list(mapping=rows))["test"]
    repeated = process_dataset(raw_dataset=Dataset.from_list(mapping=rows))["test"]

    assert processed.to_list() == repeated.to_list()
    assert [row["pair_id"] for row in processed] == ["0", "1"]
    assert [row["label"] for row in processed] == ["a", "b"]
    assert len(processed) == 2
    for row, source in zip(processed, rows):
        correct_topic = source["correct_text"].rsplit(" Evnið í hesi grein er ", 1)[1]
        wrong_topic = source["wrong_text"].rsplit(" Evnið í hesi grein er ", 1)[1]
        assert row["text"].startswith(f"Greinin: {article}\n\n")
        alternatives = [
            line[3:]
            for line in row["text"].splitlines()
            if line.startswith(("a. ", "b. "))
        ]
        assert set(alternatives) == {correct_topic, wrong_topic}
        assert alternatives[ord(row["label"]) - ord("a")] == correct_topic


@pytest.mark.parametrize(
    "correct_text,wrong_text",
    [
        ("article without suffix", "article Evnið í hesi grein er mentan"),
        (
            "article A Evnið í hesi grein er búskapur",
            "article B Evnið í hesi grein er mentan",
        ),
        (
            "article Evnið í hesi grein er búskapur",
            "article Evnið í hesi grein er búskapur",
        ),
    ],
)
def test_process_dataset_rejects_malformed_pairs(
    correct_text: str, wrong_text: str
) -> None:
    """Reject invalid pair text through the public processing interface."""
    with pytest.raises(ValueError):
        process_dataset(
            raw_dataset=Dataset.from_list(
                mapping=[{"correct_text": correct_text, "wrong_text": wrong_text}]
            )
        )
