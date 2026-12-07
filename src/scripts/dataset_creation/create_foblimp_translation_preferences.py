"""Create the Faroese FoBlimp translation-preference dataset."""

import random

from datasets import Dataset, DatasetDict, load_dataset

try:
    from dataset_utils import upload_private
except ModuleNotFoundError:
    from src.scripts.dataset_creation.dataset_utils import upload_private

SOURCE_DATASET = "jekunz/FoBLiMP"
SOURCE_REVISION = "2a87620eacf2a7f007222d7ffad84919f4d62d57"
TARGET_DATASET = "EuroEval/foblimp-translation-preferences"
SEED = 42


def main() -> None:
    """Download, process, and privately upload the dataset.

    Raises:
        TypeError: If the Hub source does not return a Dataset split.
    """
    source = load_dataset(
        path=SOURCE_DATASET,
        name="translation_pairs",
        revision=SOURCE_REVISION,
        split="train",
    )
    if not isinstance(source, Dataset):
        raise TypeError("Expected the source split to be a Dataset")
    upload_private(
        dataset=DatasetDict({"test": process_dataset(source)}),
        repository_id=TARGET_DATASET,
    )


def process_dataset(source: Dataset) -> Dataset:
    """Convert translation preference pairs into randomly ordered choices.

    Args:
        source: Source rows containing ``correct_text`` and ``wrong_text``.

    Returns:
        A test split with choices encoded as text and an aligned ``a``/``b`` label.

    Raises:
        ValueError: If a row has missing, blank, or identical candidates.
    """
    if len(source) != 680:
        raise ValueError(f"Expected 680 source pairs, found {len(source)}")
    rng = random.Random(SEED)
    rows = []
    for index, row in enumerate(source):
        correct = row["correct_text"]
        wrong = row["wrong_text"]
        if not isinstance(correct, str) or not isinstance(wrong, str):
            raise ValueError(f"Row {index} must contain string candidates")
        if not correct.strip() or not wrong.strip() or correct == wrong:
            raise ValueError(f"Row {index} has blank or identical candidates")
        correct_first = rng.choice((True, False))
        options = [correct, wrong] if correct_first else [wrong, correct]
        rows.append(
            {
                "text": f"a. {options[0]}\nb. {options[1]}",
                "label": "a" if correct_first else "b",
                "pair_id": index,
            }
        )
    return Dataset.from_list(rows)


if __name__ == "__main__":
    main()
