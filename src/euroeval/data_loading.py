"""Functions related to the loading of the data."""

import collections.abc as c
import logging
import sys
import time
import typing as t

import httpx
import requests
from datasets import Dataset, DatasetDict, load_dataset
from datasets.exceptions import DatasetsError
from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError
from numpy.random import Generator, default_rng

from .constants import SUPPORTED_FILE_FORMATS_FOR_LOCAL_DATASETS
from .exceptions import HuggingFaceHubDown, InvalidBenchmark
from .logging_utils import log, no_terminal_output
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
    """
    if isinstance(dataset_config.source, str):
        dataset = _load_hub_dataset(
            dataset_config=dataset_config, cache_dir=cache_dir, api_key=api_key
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


def _load_hub_dataset(
    dataset_config: "DatasetConfig", cache_dir: str, api_key: str | None
) -> "DatasetDict":
    """Download a Hub dataset, retrying only transient access failures.

    Args:
        dataset_config:
            The configuration identifying the Hub dataset and its revision.
        cache_dir:
            The directory to cache the dataset.
        api_key:
            An optional explicit Hugging Face token.

    Returns:
        The downloaded dataset.

    Raises:
        InvalidBenchmark:
            If the dataset is missing, inaccessible, or fails permanently.
        HuggingFaceHubDown:
            If transient Hub failures persist through the retry budget.
    """
    retry_delays = (30, 60, 90, 120, 150, 180)
    source, _, name = dataset_config.source.partition("::")
    token = get_hf_token(api_key=api_key)
    last_transient_error: Exception | None = None

    for attempt in range(len(retry_delays) + 1):
        try:
            with no_terminal_output():
                return load_dataset(
                    path=source,
                    name=name or None,
                    cache_dir=cache_dir,
                    revision=dataset_config.revision,
                    token=token,
                )
        except Exception as error:
            chain = _error_chain(error)
            status = next(
                (
                    getattr(getattr(item, "response", None), "status_code", None)
                    for item in chain
                    if isinstance(item, HfHubHTTPError)
                ),
                None,
            )
            if (
                any(
                    isinstance(
                        item,
                        (
                            ConnectionError,
                            requests.ConnectionError,
                            requests.Timeout,
                            httpx.TransportError,
                        ),
                    )
                    for item in chain
                )
                or status == 429
                or (status is not None and status >= 500)
            ):
                last_transient_error = error
                if attempt < len(retry_delays):
                    delay = retry_delays[attempt]
                    log(
                        f"Transient Hugging Face dataset load failure for "
                        f"{dataset_config.source!r} "
                        f"(error type {type(error).__name__}); retrying in {delay}s "
                        f"(attempt {attempt + 2}/{len(retry_delays) + 1}).",
                        level=logging.DEBUG,
                    )
                    time.sleep(delay)
                    continue
                break
            if status in (401, 403):
                message = (
                    f"Credentials were not authorised to access dataset "
                    f"{dataset_config.source!r} (Hub HTTP status {status})."
                )
            elif any(
                isinstance(
                    item, (FileNotFoundError, DatasetsError, RepositoryNotFoundError)
                )
                for item in chain
            ) or (isinstance(error, HfHubHTTPError) and status == 404):
                message = (
                    f"Failed to load dataset {dataset_config.source!r} "
                    f"(error type {type(error).__name__})."
                )
            else:
                message = (
                    f"Failed to load dataset {dataset_config.source!r} "
                    f"(error type {type(error).__name__}, Hub HTTP status "
                    f"{status if status is not None else 'unknown'})."
                )
            raise InvalidBenchmark(message) from error

    raise HuggingFaceHubDown(
        "Hugging Face dataset access remained unavailable after "
        f"{len(retry_delays) + 1} attempts over approximately 10.5 minutes."
    ) from last_transient_error


def _error_chain(error: Exception) -> list[Exception]:
    """Return an exception and its cause/context chain without revisiting nodes.

    Args:
        error:
            The exception whose linked causes and contexts should be traversed.

    Returns:
        The exception chain, with each exception included at most once.
    """
    chain: list[Exception] = []
    pending: list[Exception] = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        chain.append(current)
        for linked in (current.__cause__, current.__context__):
            if isinstance(linked, Exception):
                pending.append(linked)
    return chain
