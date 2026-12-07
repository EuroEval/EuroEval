"""Create the unofficial Faroese FoBCoMP topic-classification dataset."""

import random
import re
from pathlib import Path

from datasets import Dataset, DatasetDict, load_dataset
from huggingface_hub import DatasetCard

try:
    from dataset_utils import SEED, upload_private
except ModuleNotFoundError:
    from src.scripts.dataset_creation.dataset_utils import SEED, upload_private

SOURCE_DATASET = "jekunz/FoBCoMP"
SOURCE_REVISION = "21845aa544fd3a9cd6f05a5ba9e4cb5e723365c8"
TARGET_DATASET = "EuroEval/fobcomp-topic-classification"
TOPIC_SUFFIX = re.compile(r"^(.*) Evnið í hesi grein er (.+)$", re.DOTALL)


def main() -> None:
    """Download, process, and privately upload the FoBCoMP test split.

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


def process_dataset(raw_dataset: Dataset) -> DatasetDict:
    """Convert FoBCoMP article/topic pairs into two-choice examples.

    Each source row remains a distinct pair, even when articles repeat. Topics are
    extracted only from the known terminal Faroese suffix; article content is
    otherwise preserved byte-for-byte.

    Args:
        raw_dataset:
            FoBCoMP split containing ``correct_text`` and ``wrong_text``.

    Returns:
        A dataset dictionary with the processed source rows in its test split.

    Raises:
        ValueError:
            If a row has a malformed suffix, different article prefixes, or the
            same topic in both alternatives.
    """
    rng = random.Random(x=SEED)
    rows: list[dict[str, str]] = []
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
        rows.append(
            {
                "pair_id": str(pair_id),
                "text": text,
                "label": "ab"[choices.index(correct_topic)],
            }
        )
    return DatasetDict({"test": Dataset.from_list(mapping=rows)})


if __name__ == "__main__":
    main()
