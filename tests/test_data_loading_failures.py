"""Offline regressions for public dataset-loading failure classification."""

from pathlib import Path

import pytest
import requests
from datasets import DatasetDict

import euroeval.data_loading as data_loading
from euroeval.data_loading import load_raw_data
from euroeval.data_models import DatasetConfig
from euroeval.exceptions import HuggingFaceHubDown, InvalidBenchmark


@pytest.mark.parametrize(
    "error_type",
    [
        ConnectionError,
        requests.ConnectionError,
        requests.ReadTimeout,
        FileNotFoundError,
    ],
)
def test_exhausted_dataset_loading_preserves_failure_classification(
    dataset_config: DatasetConfig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    error_type: type[Exception],
) -> None:
    """Keep outages retriable while missing datasets remain invalid benchmarks.

    Args:
        dataset_config: Configuration for a Hub-hosted dataset.
        monkeypatch: Pytest fixture replacing the network and retry delays.
        tmp_path: Isolated dataset cache path.
        error_type: Failure reported by the dataset provider.
    """
    failures: list[Exception] = []

    def unavailable(**kwargs: object) -> DatasetDict:
        """Fail each dataset request with a distinct provider exception.

        Args:
            **kwargs: Dataset provider settings.

        """
        error = error_type("dataset unavailable")
        failures.append(error)
        raise error

    monkeypatch.setattr(data_loading, "load_dataset", unavailable)
    monkeypatch.setattr(data_loading, "get_hf_token", lambda **kwargs: None)
    monkeypatch.setattr(data_loading.time, "sleep", lambda seconds: None)
    expected = (
        InvalidBenchmark if error_type is FileNotFoundError else HuggingFaceHubDown
    )
    with pytest.raises(expected) as caught:
        load_raw_data(
            dataset_config=dataset_config, cache_dir=str(tmp_path), api_key=None
        )
    assert failures
    if expected is HuggingFaceHubDown:
        assert caught.value.__cause__ is failures[-1]
