"""Create the Faroese FoBLiMP MultiBLiMP pairwise dataset."""

import random

from datasets import Dataset, DatasetDict, load_dataset
from huggingface_hub import DatasetCard, DatasetCardData

if __package__:
    from .dataset_utils import SEED, upload_private
else:
    from dataset_utils import SEED, upload_private

SOURCE_DATASET = "jekunz/FoBLiMP"
SOURCE_REVISION = "2a87620eacf2a7f007222d7ffad84919f4d62d57"
TARGET_DATASET = "EuroEval/foblimp-multiblimp"
EXPECTED_ROWS = 232


def main() -> None:
    """Download, convert, and privately upload only the MultiBLiMP split.

    Raises:
        ValueError: If the upstream split does not contain exactly 232 pairs.
    """
    source = load_dataset(
        path=SOURCE_DATASET,
        name="default",
        revision=SOURCE_REVISION,
        split="multiblimp",
    )
    if len(source) != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} pairs, received {len(source)}")
    dataset = process_dataset(source=source)
    upload_private(dataset=DatasetDict({"test": dataset}), repository_id=TARGET_DATASET)
    card_data = DatasetCardData(
        license="cc-by-4.0", language=["fo"], pretty_name="FoBLiMP-MultiBLiMP"
    )
    card = DatasetCard(
        f"""---\n{card_data}\n---

# FoBLiMP-MultiBLiMP

A Faroese pairwise subject–verb agreement evaluation set, converted from the
`multiblimp` split of [FoBLiMP](https://huggingface.co/datasets/jekunz/FoBLiMP).
Only the MultiBLiMP agreement subset is included. It contains 232 rows, one per
source pair; repeated sentences are retained and are not independent observations.
Pair identifiers are source-row positions because the source has no pair ID field.

Upstream revision: `{SOURCE_REVISION}`. This unofficial conversion has only a test
split: no training or validation examples. All 232 pairs are evaluated zero-shot,
without bootstrap resampling. Option order is shuffled deterministically with seed
{SEED}; labels `a` and `b` identify the grammatical sentence by its displayed position.

EuroEval reports accuracy using prompted choice-label probabilities when available,
with generation fallback otherwise. This does not reproduce the original benchmark
scoring of whole sentences using mean per-token perplexity. Scores are not directly
comparable. Only subject–verb agreement is tested, not translation quality or absolute
acceptability of an isolated sentence.

The inherited agreement-subset licence is
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cite both the original
minimal-pair benchmark and its Faroese adaptation:

- Jaap Jumelet, Leonie Weissweiler, and Arianna Bisazza. 2025.
  [MultiBLiMP 1.0: A Massively Multilingual Benchmark of Linguistic Minimal
  Pairs](https://arxiv.org/abs/2504.02768).
- Jenny Kunz, Iben Nyholm Debess, and Annika Simonsen. 2025.
  [Family Matters: Language Transfer and Merging for Adapting Small LLMs to
  Faroese](https://arxiv.org/abs/2510.00810).

The upstream collection also credits Scalvini, Debess, Simonsen, and Einarsson (2025),
[Rethinking Low-Resource MT](https://aclanthology.org/2025.nodalida-1.62/), for its
separate translation-pair subset. That subset is excluded here; it is not the source
of these agreement pairs.
"""
    )
    card.push_to_hub(repo_id=TARGET_DATASET)


def process_dataset(source: Dataset) -> Dataset:
    """Convert upstream grammaticality pairs to two-choice examples.

    Args:
        source: The upstream ``multiblimp`` split.

    Returns:
        A test split containing one row per upstream pair.

    Raises:
        ValueError: If a row is missing required columns or contains invalid sentences.
    """
    rng = random.Random(SEED)
    rows = []
    for position, row in enumerate(source):
        try:
            correct = row["correct_text"]
            incorrect = row["wrong_text"]
        except KeyError as error:
            raise ValueError(
                f"Missing sentence column at source position {position}"
            ) from error
        if (
            not isinstance(correct, str)
            or not isinstance(incorrect, str)
            or not correct.strip()
            or not incorrect.strip()
            or correct.strip() == incorrect.strip()
        ):
            raise ValueError(f"Malformed sentence pair at source position {position}")
        choices = [correct, incorrect]
        rng.shuffle(choices)
        text = (
            "Hvør setningur er grammatiskt rættur?\n"
            "Vel setningin, sum hevur rætt samsvar millum grundlið og sagnorð.\n"
            f"a. {choices[0]}\n"
            f"b. {choices[1]}"
        )
        label = "ab"[choices.index(correct)]
        rows.append({"text": text, "label": label, "pair_id": str(position)})
    return Dataset.from_list(rows)


if __name__ == "__main__":
    main()
