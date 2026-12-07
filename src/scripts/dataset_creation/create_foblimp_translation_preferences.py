"""Create the Faroese FoBlimp translation-preference dataset."""

import io
import random

from datasets import Dataset, DatasetDict, load_dataset
from huggingface_hub import HfApi

if __package__:
    from .dataset_processing import SEED
    from .dataset_utils import upload_private
else:
    from dataset_processing import SEED
    from dataset_utils import upload_private

SOURCE_DATASET = "jekunz/FoBLiMP"
SOURCE_REVISION = "2a87620eacf2a7f007222d7ffad84919f4d62d57"
TARGET_DATASET = "EuroEval/foblimp-translation-preferences"
DATASET_CARD = """---
language:
- fo
license: cc-by-sa-4.0
task_categories:
- text-classification
---

# FoBlimp Translation Preferences

This dataset contains Faroese translation pairs from
[FoBlimp](https://huggingface.co/datasets/jekunz/FoBLiMP), with the original human-rated
better and worse translations retained. Each example asks which translation is better.
The English source sentence is not included. Repeated pairs are preserved, so they are
not necessarily independent.

The 680 source rows are provided as a test-only, zero-shot benchmark. Candidate order is
randomised deterministically; the label identifies the better translation. This is a
source-unconditioned preference task, not translation generation or a substitute for
perplexity evaluation.

The source dataset is licensed under [CC BY-SA 4.0]
(https://creativecommons.org/licenses/by-sa/4.0/).

Citations:

> Jenny Kunz, Iben Nyholm Debess, and Annika Simonsen. 2025. [Family Matters: Language
> Transfer and Merging for Adapting Small LLMs to Faroese](https://arxiv.org/abs/2510.00810).
>
> Barbara Scalvini, Iben Nyholm Debess, Annika Simonsen, and Hafsteinn Einarsson.
> 2025. [Rethinking Low-Resource MT: The Surprising Effectiveness of Fine-Tuned
> Multilingual Models in the LLM Age](https://aclanthology.org/2025.nodalida-1.62/).

Source revision: 2a87620eacf2a7f007222d7ffad84919f4d62d57.
"""


def main() -> None:
    """Download, process, and privately upload the dataset.

    Raises:
        TypeError: If the Hub source does not return a Dataset split.
        ValueError: If the Hub source does not contain 680 rows.
    """
    source = load_dataset(
        path=SOURCE_DATASET,
        name="default",
        split="translation_pairs",
        revision=SOURCE_REVISION,
    )
    if not isinstance(source, Dataset):
        raise TypeError("Expected the source split to be a Dataset")
    if len(source) != 680:
        raise ValueError(f"Expected 680 source pairs, found {len(source)}")
    upload_private(
        dataset=DatasetDict({"test": process_dataset(source=source)}),
        repository_id=TARGET_DATASET,
    )
    HfApi().upload_file(
        path_or_fileobj=io.BytesIO(DATASET_CARD.encode("utf-8")),
        path_in_repo="README.md",
        repo_id=TARGET_DATASET,
        repo_type="dataset",
        commit_message="Add dataset card",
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
    rng = random.Random(SEED)
    rows = []
    for index, row in enumerate(source):
        try:
            correct = row["correct_text"]
            wrong = row["wrong_text"]
        except KeyError as error:
            raise ValueError(f"Row {index} is missing a candidate") from error
        if not isinstance(correct, str) or not isinstance(wrong, str):
            raise ValueError(f"Row {index} must contain string candidates")
        if not correct.strip() or not wrong.strip() or correct == wrong:
            raise ValueError(f"Row {index} has blank or identical candidates")
        correct_first = rng.choice((True, False))
        options = [correct, wrong] if correct_first else [wrong, correct]
        rows.append(
            {
                "text": (
                    "Hvør týðing er best? Vel tað alternativið, sum er best týtt.\n"
                    f"a. {options[0]}\nb. {options[1]}"
                ),
                "label": "a" if correct_first else "b",
                "pair_id": index,
            }
        )
    return Dataset.from_list(rows)


if __name__ == "__main__":
    main()
