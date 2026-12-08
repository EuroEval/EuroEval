"""Create the unofficial Faroese FoBCoMP topic-classification dataset."""

import random
import re
from pathlib import Path

from datasets import Dataset, DatasetDict, load_dataset
from huggingface_hub import DatasetCard

if __package__:
    from .dataset_utils import SEED, upload_private
else:
    from dataset_utils import SEED, upload_private

SOURCE_DATASET = "jekunz/FoBCoMP"
SOURCE_REVISION = "21845aa544fd3a9cd6f05a5ba9e4cb5e723365c8"
TARGET_DATASET = "EuroEval/fobcomp"
TOPIC_SUFFIX = re.compile(r"^(.*) Evnið í hesi grein er (.+)$", re.DOTALL)


def main() -> None:
    """Download, process, and privately upload the FoBCoMP train/test splits.

    Raises:
        TypeError:
            If loading the upstream split does not produce a Dataset.
        ValueError:
            If the source split does not contain its expected 234 pairs.
    """
    source = load_dataset(
        path=SOURCE_DATASET, split="topic_classification", revision=SOURCE_REVISION
    )
    if not isinstance(source, Dataset):
        raise TypeError("FoBCoMP topic_classification must be a Dataset")
    if len(source) != 234:
        raise ValueError(f"Expected 234 source pairs, received {len(source)}")
    dataset = process_dataset(raw_dataset=source)
    upload_private(dataset=dataset, repository_id=TARGET_DATASET)
    card_path = Path(__file__).with_name("fobcomp_topic_classification_card.md")
    DatasetCard(card_path.read_text()).push_to_hub(repo_id=TARGET_DATASET)


def process_dataset(raw_dataset: Dataset, train_size: int = 32) -> DatasetDict:
    """Convert FoBCoMP article/topic pairs into two-choice examples.

    Each source row remains a distinct pair, even when articles repeat. All pairs
    for an article are kept in the same split. Topics are extracted only from the
    known terminal Faroese suffix; article content is otherwise preserved.

    Args:
        raw_dataset:
            FoBCoMP split containing ``correct_text`` and ``wrong_text``.
        train_size:
            Target number of training pairs; whole-article grouping may prevent an
            exact match.

    Returns:
        A dataset dictionary containing ``train`` and ``test`` splits.

    Raises:
        ValueError:
            If a row has a malformed suffix, different article prefixes, or the
            same topic in both alternatives.
    """
    if train_size < 1 or train_size >= len(raw_dataset):
        raise ValueError("train_size must leave non-empty train and test splits")

    rng = random.Random(x=SEED)
    groups: dict[str, list[dict[str, str]]] = {}
    for pair_id, row in enumerate(raw_dataset):
        correct = TOPIC_SUFFIX.fullmatch(row["correct_text"])
        wrong = TOPIC_SUFFIX.fullmatch(row["wrong_text"])
        if correct is None or wrong is None:
            raise ValueError(f"Malformed FoBCoMP topic pair at row {pair_id}")
        article, correct_topic = correct.groups()
        wrong_article, wrong_topic = wrong.groups()
        if article != wrong_article:
            raise ValueError(f"Mismatched article text at row {pair_id}")
        if correct_topic == wrong_topic:
            raise ValueError(f"Identical topic alternatives at row {pair_id}")

        choices = [correct_topic, wrong_topic]
        rng.shuffle(choices)
        text = (
            f"Greinin: {article}\n\nHvat er evnið í hesi grein?\n"
            f"Evni:\na. {choices[0]}\nb. {choices[1]}"
        )
        groups.setdefault(article, []).append(
            {
                "pair_id": str(pair_id),
                "text": text,
                "label": "ab"[choices.index(correct_topic)],
            }
        )

    shuffled_groups = list(groups.values())
    rng.shuffle(shuffled_groups)
    subsets: dict[int, tuple[int, ...]] = {0: ()}
    for index, group in enumerate(shuffled_groups):
        for size, indices in list(subsets.items()):
            new_size = size + len(group)
            if new_size < len(raw_dataset) and new_size not in subsets:
                subsets[new_size] = (*indices, index)
    feasible = [size for size in subsets if size > 0]
    if not feasible:
        raise ValueError("Article groups do not permit non-empty train and test splits")
    selected_size = min(
        feasible, key=lambda size: (abs(size - train_size), size > train_size)
    )
    selected_indices = set(subsets[selected_size])

    train_rows = [
        row
        for index, group in enumerate(shuffled_groups)
        if index in selected_indices
        for row in group
    ]
    test_rows = [
        row
        for index, group in enumerate(shuffled_groups)
        if index not in selected_indices
        for row in group
    ]
    return DatasetDict(
        {
            "train": Dataset.from_list(mapping=train_rows),
            "test": Dataset.from_list(mapping=test_rows),
        }
    )


if __name__ == "__main__":
    main()
