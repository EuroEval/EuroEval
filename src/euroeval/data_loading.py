"""Functions related to the loading of the data."""

import collections.abc as c
import logging
import sys
import time
import typing as t

import requests
from datasets import Dataset, DatasetDict, load_dataset
from datasets.exceptions import DatasetsError
from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError
from numpy.random import Generator, default_rng

from .constants import SUPPORTED_FILE_FORMATS_FOR_LOCAL_DATASETS
from .exceptions import HuggingFaceHubDown, InvalidBenchmark
from .logging_utils import log, no_terminal_output
from .string_utils import unscramble
from .tasks import EUROPEAN_VALUES
from .utils import get_hf_token

if t.TYPE_CHECKING:
    from .data_models import BenchmarkConfig, DatasetConfig


def load_data(
    rng: Generator,
    dataset_config: "DatasetConfig",
    benchmark_config: "BenchmarkConfig",
    create_validation_split: bool = False,
) -> list["DatasetDict"]:
    """Load the raw bootstrapped datasets.

    Args:
        rng:
            The random number generator to use.
        dataset_config:
            The configuration for the dataset.
        benchmark_config:
            The configuration for the benchmark.
        create_validation_split (optional):
            Whether to derive a validation split from training data when the dataset has
            no configured validation split. This is intended for non-generative
            fine-tuning only.

    Returns:
        A list of bootstrapped datasets, one for each iteration.

    Raises:
        InvalidBenchmark:
            If a validation split is requested but the training data has fewer than two
            examples.
    """
    dataset = load_raw_data(
        dataset_config=dataset_config,
        cache_dir=benchmark_config.cache_dir,
        api_key=benchmark_config.api_key,
    )

    # Apply custom preprocessing function if configured
    if dataset_config.preprocessing_func is not None:
        dataset = dataset_config.preprocessing_func(dataset)

    # Always add an index column to the dataset, so that we can easily identify which
    # example is which when we're bootstrapping
    for split_name, split in dataset.items():
        if "index" not in split.features:
            split = split.add_column(name="index", column=range(len(split)))
            assert isinstance(split, Dataset), (
                f"Expected a Dataset object after adding an index column, but got "
                f"{type(split)}."
            )
            dataset[split_name] = split

    if (
        not benchmark_config.evaluate_test_split
        and dataset_config.val_split is not None
    ):
        dataset["test"] = dataset["val"]

    splits = [split for split in ["train", "val", "test"] if split in dataset]

    # Remove empty examples from the datasets
    for text_feature in ["tokens", "text"]:
        for split in splits:
            if text_feature in dataset[split].features:
                dataset = dataset.filter(lambda x: len(x[text_feature]) > 0)

    # Derive a deterministic validation holdout from non-empty training rows before
    # bootstrapping. Keep original indices so the two partitions remain disjoint.
    if (
        create_validation_split
        and dataset_config.val_split is None
        and "val" not in dataset
    ):
        train = dataset["train"]
        if len(train) < 2:
            raise InvalidBenchmark(
                "At least two training examples are required to create a validation "
                "split when no validation split is configured."
            )
        num_validation_examples = max(1, round(len(train) * 0.2))
        num_validation_examples = min(num_validation_examples, len(train) - 1)
        validation_indices = set(
            default_rng(seed=4242)
            .choice(len(train), size=num_validation_examples, replace=False)
            .tolist()
        )
        training_indices = [
            idx for idx in range(len(train)) if idx not in validation_indices
        ]
        dataset["val"] = train.select(sorted(validation_indices))
        dataset["train"] = train.select(training_indices)
        splits.insert(1, "val")

    # If we are testing then truncate the test set, unless we need the full set for
    # evaluation
    if hasattr(sys, "_called_from_test") and dataset_config.task != EUROPEAN_VALUES:
        # Truncate test set to one sample for testing
        dataset["test"] = dataset["test"].select(range(1))

    # Bootstrap the splits, if applicable
    if dataset_config.bootstrap_samples:
        bootstrapped_splits: dict[str, c.Sequence["Dataset"]] = dict()
        for split in splits:
            bootstrap_indices = rng.integers(
                0,
                len(dataset[split]),
                size=(benchmark_config.num_iterations, len(dataset[split])),
            )
            bootstrapped_splits[split] = [
                dataset[split].select(bootstrap_indices[idx])
                for idx in range(benchmark_config.num_iterations)
            ]
        datasets = [
            DatasetDict(
                {
                    split: bootstrapped_splits[split][idx]
                    for split in ["train", "val", "test"]
                    if split in bootstrapped_splits
                }
            )
            for idx in range(benchmark_config.num_iterations)
        ]
    else:
        datasets = [dataset] * benchmark_config.num_iterations

    return datasets


def load_raw_data(
    dataset_config: "DatasetConfig", cache_dir: str, api_key: str | None
) -> "DatasetDict":
    """Load the raw dataset.

    Args:
        dataset_config:
            The configuration for the dataset.
        cache_dir:
            The directory to cache the dataset.
        api_key:
            The API key to use as the Hugging Face token.

    Returns:
        The dataset.

    Raises:
        InvalidBenchmark:
            If the dataset cannot be loaded.
        HuggingFaceHubDown:
            If the Hugging Face Hub is down.
    """
    # Case where the dataset source is a Hugging Face ID
    if isinstance(dataset_config.source, str):
        num_attempts = 5
        transient_error: Exception | None = None
        for _ in range(num_attempts):
            try:
                with no_terminal_output():
                    dataset = load_dataset(
                        path=dataset_config.source.split("::")[0],
                        name=(
                            dataset_config.source.split("::")[1]
                            if "::" in dataset_config.source
                            else None
                        ),
                        cache_dir=cache_dir,
                        revision=dataset_config.revision,
                        token=unscramble("XbjeOLhwebEaSaDUMqqaPaPIhgOcyOfDpGnX_"),
                    )
                break
            except (
                FileNotFoundError,
                ConnectionError,
                DatasetsError,
                RepositoryNotFoundError,
                requests.ConnectionError,
                requests.ReadTimeout,
            ) as error:
                if isinstance(
                    error,
                    (ConnectionError, requests.ConnectionError, requests.ReadTimeout),
                ):
                    transient_error = error
                try:
                    with no_terminal_output():
                        dataset = load_dataset(
                            path=dataset_config.source.split("::")[0],
                            name=(
                                dataset_config.source.split("::")[1]
                                if "::" in dataset_config.source
                                else None
                            ),
                            cache_dir=cache_dir,
                            revision=dataset_config.revision,
                            token=get_hf_token(api_key=api_key),
                        )
                    break
                except (
                    FileNotFoundError,
                    ConnectionError,
                    DatasetsError,
                    RepositoryNotFoundError,
                    requests.ConnectionError,
                    requests.ReadTimeout,
                ) as e:
                    if isinstance(
                        e,
                        (
                            ConnectionError,
                            requests.ConnectionError,
                            requests.ReadTimeout,
                        ),
                    ):
                        transient_error = e
                    log(
                        f"Failed to load dataset {dataset_config.source!r}, due to "
                        f"the following error: {e}. Retrying...",
                        level=logging.DEBUG,
                    )
                    time.sleep(1)
                    continue
            except HfHubHTTPError:
                raise HuggingFaceHubDown()
        else:
            if transient_error is not None:
                raise HuggingFaceHubDown() from transient_error
            raise InvalidBenchmark(
                f"Failed to load dataset {dataset_config.source!r} after "
                f"{num_attempts} attempts. Run with --verbose or set FULL_LOG=1 to see "
                "the individual errors."
            )

    # Case where the dataset source is a dictionary with keys "train", "val" and "test",
    # with the values pointing to local CSV files
    else:
        split_mapping = dict(
            train=dataset_config.train_split,
            val=dataset_config.val_split,
            test=dataset_config.test_split,
        )
        data_files = {
            config_split: dataset_config.source[source_split]
            for source_split, config_split in split_mapping.items()
            if source_split in dataset_config.source and config_split is not None
        }

        # Get the file extension and ensure that all files have the same extension
        file_extensions = {
            config_split: dataset_config.source[source_split].split(".")[-1]
            for source_split, config_split in split_mapping.items()
            if source_split in dataset_config.source and config_split is not None
        }
        if len(set(file_extensions.values())) != 1:
            raise InvalidBenchmark(
                "All data files in a custom dataset must have the same file extension. "
                f"Got the extensions {', '.join(file_extensions.values())} for the "
                f"dataset {dataset_config.name!r}."
            )
        file_extension = list(file_extensions.values())[0]

        # Check that the file extension is supported
        if file_extension not in SUPPORTED_FILE_FORMATS_FOR_LOCAL_DATASETS:
            raise InvalidBenchmark(
                "Unsupported file extension for custom dataset. Supported file "
                "extensions are "
                f"{', '.join(SUPPORTED_FILE_FORMATS_FOR_LOCAL_DATASETS)}, but got "
                f"{file_extension!r}."
            )

        # Load the dataset
        with no_terminal_output():
            dataset = load_dataset(
                path=file_extension, data_files=data_files, cache_dir=cache_dir
            )

    assert isinstance(dataset, DatasetDict)
    # Normalise the split keys to the standard names ("train", "val", "test")
    # that the rest of the codebase expects.  Community datasets may use
    # non-standard names such as "training", "validation", or "eval".
    dataset = DatasetDict(
        {
            standard_name: dataset[hf_name]
            for standard_name, hf_name in [
                ("train", dataset_config.train_split),
                ("val", dataset_config.val_split),
                ("test", dataset_config.test_split),
            ]
            if hf_name is not None
        }
    )

    return dataset
