"""Create the Faroese FoBLiMP pairwise acceptability dataset."""

import random

from datasets import Dataset, DatasetDict, load_dataset

if __package__:
    from .dataset_utils import SEED, upload_private
else:
    from dataset_utils import SEED, upload_private

SOURCE_DATASET = "jekunz/FoBLiMP"
SOURCE_REVISION = "2a87620eacf2a7f007222d7ffad84919f4d62d57"
TARGET_DATASET = "EuroEval/foblimp-pairwise-linguistic-acceptability"
EXPECTED_ROWS = 232
TARGET_TRAIN_ROWS = 32


def main() -> None:
    """Download, convert, and privately upload the MultiBLiMP split.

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
    upload_private(dataset=dataset, repository_id=TARGET_DATASET)


def process_dataset(source: Dataset) -> DatasetDict:
    """Convert upstream pairs and create leakage-safe train and test splits.

    Pairs sharing any candidate sentence are placed in the same split. The
    deterministic split targets 32 training pairs, choosing the closest feasible
    size when connected components prevent an exact match.

    Args:
        source: The upstream ``multiblimp`` split.

    Returns:
        A dataset with nonempty train and test splits.

    Raises:
        ValueError: If rows lack valid sentence pairs or no two splits are possible.
    """
    rng = random.Random(SEED)
    rows = []
    sentences = []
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
        rows.append(
            {
                "text": (
                    "Hvør setningur er grammatiskt rættur?\n"
                    "Vel setningin, sum hevur rætt samsvar millum grundlið og "
                    "sagnorð.\n"
                    f"a. {choices[0]}\n"
                    f"b. {choices[1]}"
                ),
                "label": "ab"[choices.index(correct)],
                "pair_id": str(position),
            }
        )
        sentences.append((correct, incorrect))

    components = _pair_components(sentences=sentences)
    train_component_ids = _select_train_components(
        components=components, target=TARGET_TRAIN_ROWS, total=len(rows)
    )
    train_ids = {
        index
        for component_id in train_component_ids
        for index in components[component_id]
    }
    train_rows = [row for index, row in enumerate(rows) if index in train_ids]
    test_rows = [row for index, row in enumerate(rows) if index not in train_ids]
    if not train_rows or not test_rows:
        raise ValueError("Repeated sentences prevent creating nonempty train and test")
    return DatasetDict(
        {"train": Dataset.from_list(train_rows), "test": Dataset.from_list(test_rows)}
    )


def _pair_components(sentences: list[tuple[str, str]]) -> list[list[int]]:
    """Group pair indices connected through repeated candidate sentences.

    Returns:
        Connected groups of source-row positions.
    """
    parent = list(range(len(sentences)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    first_pair_by_sentence: dict[str, int] = {}
    for index, pair in enumerate(sentences):
        for sentence in pair:
            if sentence in first_pair_by_sentence:
                left = find(index)
                right = find(first_pair_by_sentence[sentence])
                parent[left] = right
            else:
                first_pair_by_sentence[sentence] = index
    groups: dict[int, list[int]] = {}
    for index in range(len(sentences)):
        groups.setdefault(find(index), []).append(index)
    return sorted(groups.values(), key=lambda group: group[0])


def _select_train_components(
    components: list[list[int]], target: int, total: int
) -> set[int]:
    """Choose a deterministic component subset nearest the requested size.

    Returns:
        Indices of the selected training components.

    Raises:
        ValueError: If no nonempty train and test splits can be formed.
    """
    reachable: dict[int, tuple[int, ...]] = {0: ()}
    for component_id, component in enumerate(components):
        size = len(component)
        additions = {
            count + size: selection + (component_id,)
            for count, selection in reachable.items()
            if count + size < total
        }
        for count, selection in additions.items():
            if count not in reachable or selection < reachable[count]:
                reachable[count] = selection
    valid = [count for count in reachable if 0 < count < total]
    if not valid:
        raise ValueError("Repeated sentences prevent creating nonempty train and test")
    selected_count = min(valid, key=lambda count: (abs(count - target), count))
    return set(reachable[selected_count])


if __name__ == "__main__":
    main()
