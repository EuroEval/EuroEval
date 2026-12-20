# /// script
# requires-python = ">=3.10,<4.0"
# dependencies = [
#     "datasets==4.8.3",
#     "huggingface-hub==1.7.2",
# ]
# ///

"""Create the Dutch ObviousQA-nl dataset and upload it to the HF Hub."""

import random
import string
import typing as t
from collections import Counter

from datasets import DatasetDict, load_dataset
from huggingface_hub import HfApi


def main() -> None:
    """Create the Dutch ObviousQA-nl dataset and upload it to the HF Hub."""
    source = load_dataset("AIStudioDelta/ObviousQA-nl", "all")

    # Move whole fact groups from train to val until about 2,000 train samples remain.
    # A fact group holds all questions about the same fact (matched pairs, paraphrases
    # and duplicates), so related questions never end up in different splits. The
    # English ObviousQA has the same fact groups, so it gets the same split.
    group_sizes = Counter(source["train"]["fact_group"])
    groups = sorted(group_sizes)
    random.Random(4242).shuffle(groups)
    val_groups: set[str] = set()
    num_train = source["train"].num_rows
    for group in groups:
        if num_train <= 2_000:
            break
        val_groups.add(group)
        num_train -= group_sizes[group]

    dataset = DatasetDict(
        {
            "train": source["train"].filter(
                lambda group: group not in val_groups, input_columns="fact_group"
            ),
            "val": source["train"].filter(
                lambda group: group in val_groups, input_columns="fact_group"
            ),
            "test": source["test"],
        }
    )

    dataset = dataset.map(format_row, remove_columns=dataset["train"].column_names)

    # Cap the train and val splits; the 800 test samples are kept in full
    dataset = dataset.shuffle(seed=4242)
    dataset["train"] = dataset["train"].select(range(1024))
    dataset["val"] = dataset["val"].select(range(256))

    # Push the dataset to the Hugging Face Hub
    dataset_id = "EuroEval/obviousqa-nl-mini"
    HfApi().delete_repo(dataset_id, repo_type="dataset", missing_ok=True)
    dataset.push_to_hub(dataset_id, private=True)


def format_row(row: dict[str, t.Any]) -> dict[str, str]:
    """Format a row of the dataset into a multiple choice question.

    Args:
        row:
            A row of the original dataset.

    Returns:
        The question with its lettered choices in `text` and the correct letter in
        `label`.
    """
    letters = string.ascii_lowercase[: len(row["choices"])]
    choices = "\n".join(
        f"{letter}. {choice}"
        for letter, choice in zip(letters, row["choices"], strict=True)
    )
    return {
        "text": f"{row['question']}\nAntwoordopties:\n{choices}",
        "label": letters[row["choices"].index(row["answer"])],
    }


if __name__ == "__main__":
    main()
