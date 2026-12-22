"""Offline regressions for public dataset-loading failure classification."""

from pathlib import Path

import httpx
import pytest
import requests
from datasets import Dataset, DatasetDict
from huggingface_hub.errors import HfHubHTTPError

import euroeval.data_loading as data_loading
from euroeval.data_loading import load_raw_data
from euroeval.data_models import DatasetConfig
from euroeval.exceptions import HuggingFaceHubDown, InvalidBenchmark


def test_load_raw_data_does_not_retry_missing_dataset(
    dataset_config: DatasetConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Classify a missing Hub dataset as invalid without outage retries."""
    monkeypatch.setattr(
        data_loading,
        "load_dataset",
        lambda **kwargs: (_ for _ in ()).throw(FileNotFoundError()),
    )
    monkeypatch.setattr(data_loading, "get_hf_token", lambda **kwargs: None)

    with pytest.raises(InvalidBenchmark):
        load_raw_data(
            dataset_config=dataset_config, cache_dir=str(tmp_path), api_key=None
        )


@pytest.mark.parametrize("recovery_after_seconds", [360, 570])
def test_load_raw_data_recovers_from_long_transient_outage(
    dataset_config: DatasetConfig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    recovery_after_seconds: int,
) -> None:
    """Recover when a Hub outage lasts longer than the previous retry window.

    Args:
        dataset_config: Configuration for a Hub-hosted dataset.
        monkeypatch: Fixture replacing the network and retry clock.
        tmp_path: Isolated dataset cache path.
        recovery_after_seconds: Simulated outage duration.
    """
    elapsed = 0

    def load(**kwargs: object) -> DatasetDict:
        """Return the dataset once simulated outage time has elapsed.

        Raises:
            ConnectionError: While the simulated outage is ongoing.
        """
        if elapsed < recovery_after_seconds:
            raise ConnectionError("temporarily unavailable")
        split = Dataset.from_dict({"text": ["ready"]})
        return DatasetDict({"train": split, "val": split, "test": split})

    def sleep(seconds: float) -> None:
        nonlocal elapsed
        elapsed += seconds

    monkeypatch.setattr(data_loading, "load_dataset", load)
    monkeypatch.setattr(data_loading, "get_hf_token", lambda **kwargs: None)
    monkeypatch.setattr(data_loading.time, "sleep", sleep)

    assert load_raw_data(
        dataset_config=dataset_config, cache_dir=str(tmp_path), api_key=None
    ).keys() == {"train", "val", "test"}


@pytest.mark.parametrize("status", [429, 503])
def test_load_raw_data_retries_hub_transient_statuses(
    dataset_config: DatasetConfig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    status: int,
) -> None:
    """Retry Hub rate limiting and server failures to bounded recovery."""
    elapsed = 0
    calls = 0

    response = httpx.Response(status_code=status)

    def load(**kwargs: object) -> DatasetDict:
        nonlocal calls
        calls += 1
        if calls <= 2:
            raise HfHubHTTPError("request failed", response=response)
        split = Dataset.from_dict({"text": ["ready"]})
        return DatasetDict({"train": split, "val": split, "test": split})

    def sleep(seconds: float) -> None:
        nonlocal elapsed
        elapsed += seconds

    monkeypatch.setattr(data_loading, "load_dataset", load)
    monkeypatch.setattr(data_loading, "get_hf_token", lambda **kwargs: None)
    monkeypatch.setattr(data_loading.time, "sleep", sleep)

    assert load_raw_data(
        dataset_config=dataset_config, cache_dir=str(tmp_path), api_key=None
    ).keys() == {"train", "val", "test"}
    assert elapsed == 30


def test_load_raw_data_stops_after_bounded_transient_retries(
    dataset_config: DatasetConfig, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Report a Hub outage with its causal network failure after exhaustion."""
    failure = requests.ConnectionError("temporarily unavailable")
    monkeypatch.setattr(
        data_loading, "load_dataset", lambda **kwargs: (_ for _ in ()).throw(failure)
    )
    monkeypatch.setattr(data_loading, "get_hf_token", lambda **kwargs: None)
    monkeypatch.setattr(data_loading.time, "sleep", lambda seconds: None)

    with pytest.raises(HuggingFaceHubDown) as caught:
        load_raw_data(
            dataset_config=dataset_config, cache_dir=str(tmp_path), api_key=None
        )
    assert caught.value.__cause__ is failure


@pytest.mark.parametrize("status", [401, 403, 404])
def test_load_raw_data_tries_fallback_credential_before_missing_result(
    dataset_config: DatasetConfig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    status: int,
) -> None:
    """Try the second credential after auth or apparent-missing responses."""
    calls: list[str | None] = []
    response = httpx.Response(status_code=status)

    def load(**kwargs: object) -> DatasetDict:
        token = kwargs["token"]
        calls.append(token if isinstance(token, str) else None)
        if len(calls) == 1:
            raise HfHubHTTPError("request failed", response=response)
        split = Dataset.from_dict({"text": ["ready"]})
        return DatasetDict({"train": split, "val": split, "test": split})

    monkeypatch.setattr(data_loading, "load_dataset", load)
    monkeypatch.setattr(data_loading, "get_hf_token", lambda **kwargs: "fallback")

    assert load_raw_data(
        dataset_config=dataset_config, cache_dir=str(tmp_path), api_key="fallback"
    ).keys() == {"train", "val", "test"}
    assert calls[-1] == "fallback"
