"""Tests for the public FoBCoMP dataset processing interface."""

import pytest
from datasets import Dataset

from src.scripts.dataset_creation.create_fobcomp_topic_classification import (
    process_dataset,
)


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
    valid_rows = [
        {
            "correct_text": f"valid {index} Evnið í hesi grein er búskapur",
            "wrong_text": f"valid {index} Evnið í hesi grein er mentan",
        }
        for index in range(3)
    ]
    valid_rows.append({"correct_text": correct_text, "wrong_text": wrong_text})
    with pytest.raises(ValueError):
        process_dataset(raw_dataset=Dataset.from_list(mapping=valid_rows), train_size=1)


def test_process_dataset_splits_by_article_and_aligns_labels() -> None:
    """Preserve every source pair and keep each article in one split."""
    rows = []
    for article_id in range(6):
        article = f"Article {article_id} sharedprefix"
        for pair_id in range(2):
            rows.append(
                {
                    "correct_text": (f"{article} Evnið í hesi grein er kriminalitetur"),
                    "wrong_text": f"{article} Evnið í hesi grein er mentan",
                }
            )
    source = Dataset.from_list(mapping=rows)
    processed = process_dataset(raw_dataset=source, train_size=3)
    repeated = process_dataset(raw_dataset=source, train_size=3)

    assert {split: dataset.to_list() for split, dataset in processed.items()} == {
        split: dataset.to_list() for split, dataset in repeated.items()
    }
    assert {row["pair_id"] for dataset in processed.values() for row in dataset} == {
        str(i) for i in range(len(rows))
    }
    assert len(processed["train"]) in {2, 4}
    assert len(processed["test"]) == len(rows) - len(processed["train"])
    train_texts = [row["text"] for row in processed["train"]]
    test_texts = [row["text"] for row in processed["test"]]
    for article_id in range(6):
        article = f"Article {article_id} sharedprefix"
        assert any(article in text for text in train_texts) != any(
            article in text for text in test_texts
        )
    for row in [*processed["train"], *processed["test"]]:
        alternatives = [
            line[3:]
            for line in row["text"].splitlines()
            if line.startswith(("a. ", "b. "))
        ]
        assert alternatives[ord(row["label"]) - ord("a")] == "kriminalitetur"
        assert set(alternatives) == {"kriminalitetur", "mentan"}
