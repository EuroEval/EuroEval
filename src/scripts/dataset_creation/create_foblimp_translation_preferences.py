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
TARGET_DATASET = "EuroEval/foblimp-translation-preference"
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

All 680 source rows are retained. The deterministic grouped split contains 64 training
rows and 616 test rows, with no validation split. Candidate text repeated in any rows,
including across the source's correct and wrong columns, stays in one split. Candidate
order is randomised reproducibly; the label identifies the better translation. This is a
source-unconditioned
preference task, not translation generation or a substitute for perplexity evaluation.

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
    upload_private(dataset=process_dataset(source=source), repository_id=TARGET_DATASET)
    HfApi().upload_file(
        path_or_fileobj=io.BytesIO(DATASET_CARD.encode("utf-8")),
        path_in_repo="README.md",
        repo_id=TARGET_DATASET,
        repo_type="dataset",
        commit_message="Add dataset card",
    )


def process_dataset(source: Dataset, train_size: int = 64) -> DatasetDict:
    """Convert preference pairs and split without separating repeated candidates.

    Connected groups are formed transitively whenever any candidate text is repeated,
    including when it appears as a correct candidate in one row and a wrong candidate
    in another. Whitespace-stripped text defines identity; original text is retained.

    Args:
        source: Source rows containing ``correct_text`` and ``wrong_text``.
        train_size: Desired training size, approached without splitting groups.

    Returns:
        Training and test splits containing all converted source rows.

    Raises:
        ValueError: If candidates are invalid or no non-empty grouped split is possible.
    """
    rows = []
    parent = list(range(len(source)))

    def find(index: int) -> int:
        """Return the representative for a row's connected candidate group.

        Args:
            index: Row index whose candidate group is sought.

        Returns:
            Representative index for the connected group.
        """
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    seen: dict[str, int] = {}
    for index, row in enumerate(source):
        try:
            correct = row["correct_text"]
            wrong = row["wrong_text"]
        except KeyError as error:
            raise ValueError(f"Row {index} is missing a candidate") from error
        if not isinstance(correct, str) or not isinstance(wrong, str):
            raise ValueError(f"Row {index} must contain string candidates")
        if not correct.strip() or not wrong.strip() or correct.strip() == wrong.strip():
            raise ValueError(f"Row {index} has blank or identical candidates")
        for candidate in (correct.strip(), wrong.strip()):
            if candidate in seen:
                left, right = find(index), find(seen[candidate])
                parent[left] = right
            else:
                seen[candidate] = index
        rows.append({"correct_text": correct, "wrong_text": wrong, "pair_id": index})
    if not 0 < train_size < len(rows):
        raise ValueError("train_size must leave non-empty training and test splits")
    groups: dict[int, list[int]] = {}
    for index in range(len(rows)):
        groups.setdefault(find(index), []).append(index)
    ordered_groups = list(groups.values())
    random.Random(SEED).shuffle(ordered_groups)
    reachable: dict[int, list[int]] = {0: []}
    for group_index, group in enumerate(ordered_groups):
        for total, selected in list(reachable.items()):
            candidate_total = total + len(group)
            if candidate_total < len(rows) and candidate_total not in reachable:
                reachable[candidate_total] = [*selected, group_index]
    feasible = [size for size in reachable if 0 < size < len(rows)]
    if not feasible:
        raise ValueError("Repeated candidate groups do not permit a non-empty split")
    selected_size = min(feasible, key=lambda size: (abs(size - train_size), size))
    train_indices = {
        index
        for group_index in reachable[selected_size]
        for index in ordered_groups[group_index]
    }
    rng = random.Random(SEED)
    for row in rows:
        correct = row.pop("correct_text")
        wrong = row.pop("wrong_text")
        correct_first = rng.choice((True, False))
        options = [correct, wrong] if correct_first else [wrong, correct]
        row["text"] = (
            "Hvør týðing er best? Vel tað alternativið, sum er best týtt.\n"
            f"a. {options[0]}\nb. {options[1]}"
        )
        row["label"] = "a" if correct_first else "b"
    return DatasetDict(
        {
            "train": Dataset.from_list(
                [row for i, row in enumerate(rows) if i in train_indices]
            ),
            "test": Dataset.from_list(
                [row for i, row in enumerate(rows) if i not in train_indices]
            ),
        }
    )


if __name__ == "__main__":
    main()
