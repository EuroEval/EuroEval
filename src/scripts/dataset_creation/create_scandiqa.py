# /// script
# requires-python = ">=3.10,<4.0"
# dependencies = [
#     "datasets==3.5.0",
#     "huggingface-hub==0.24.0",
#     "pandas==2.2.0",
#     "requests==2.32.3",
# ]
# ///

"""Create the ScandiQA-mini datasets and upload them to the HF Hub."""

from datasets.dataset_dict import DatasetDict
from datasets.load import load_dataset

if __package__:
    from .dataset_utils import make_dataset_dict, preflight_private_upload
    from .qa_processing import prepare_squad_dataset
else:
    from dataset_utils import make_dataset_dict, preflight_private_upload
    from qa_processing import prepare_squad_dataset


def main() -> None:
    """Create the ScandiQA-mini datasets and upload them to the HF Hub."""
    source_dataset_id = "alexandrainst/scandi-qa"

    # Iterate over the Danish, Norwegian and Swedish languages
    for language in ["da", "no", "sv"]:
        # Load the datasets from the `alexandrainst` organisation
        source = DatasetDict(
            {
                split: load_dataset(
                    source_dataset_id, language, split=split, token=True
                )
                for split in ("train", "val", "test")
            }
        )
        prepared = prepare_squad_dataset(
            source=source,
            source_splits={"train": "train", "val": "val", "test": "test"},
            limits={split: len(source[split]) for split in ("train", "val", "test")},
        )
        dataset = make_dataset_dict(
            train=prepared["train"], validation=prepared["val"], test=prepared["test"]
        )
        target_dataset_id = f"EuroEval/scandiqa-{language}"
        if any(len(dataset[split]) < len(prepared[split]) for split in dataset):
            target_dataset_id += "-mini"

        # Push the dataset to the Hugging Face Hub
        preflight_private_upload(repository_id=target_dataset_id)
        dataset.push_to_hub(target_dataset_id, private=True)


if __name__ == "__main__":
    main()
