# /// script
# requires-python = ">=3.10,<4.0"
# dependencies = [
#     "datasets==3.6.0",
#     "huggingface-hub==0.33.0",
#     "pandas==2.3.0",
#     "requests==2.32.4",
#     "tqdm==4.67.1",
# ]
# ///

"""Create the MultiWikiQA-mini datasets and upload them to the HF Hub."""

from datasets.load import load_dataset
from tqdm.auto import tqdm

if __package__:
    from .dataset_utils import preflight_private_upload
    from .qa_processing import prepare_unsplit_squad_dataset
else:
    from dataset_utils import preflight_private_upload
    from qa_processing import prepare_unsplit_squad_dataset

LANGUAGES = [
    "da",
    "nl",
    "en",
    "fi",
    "fo",
    "fr",
    "de",
    "is",
    "it",
    "no",
    "nn",
    "es",
    "sv",
    "pl",
    "pt-pt",
    "lv",
    "lt",
    "sk",
    "uk",
    "el",
    "bg",
    "sr",
    "sl",
    "hr",
    "bs",
    "hu",
    "ro",
    "ca",
    "sq",
    "be",
    "lb",
]


def main() -> None:
    """Create the MultiWikiQA-mini datasets and upload them to the HF Hub."""
    dataset_id = "alexandrainst/multi-wiki-qa"

    for language in tqdm(LANGUAGES, desc="Generating datasets"):
        source = load_dataset(dataset_id, name=language, token=True, split="train")
        dataset = prepare_unsplit_squad_dataset(source=source)

        target_dataset_id = f"EuroEval/multi-wiki-qa-{language}"
        if sum(len(dataset[split]) for split in dataset) == 3328:
            target_dataset_id += "-mini"

        # Push the dataset to the Hugging Face Hub
        preflight_private_upload(repository_id=target_dataset_id)
        dataset.push_to_hub(target_dataset_id, private=True)


if __name__ == "__main__":
    main()
