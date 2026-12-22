"""Offline regressions for public dataset-loading failure classification."""

from pathlib import Path

import httpx
import pytest
import requests
from datasets import Dataset, DatasetDict
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

import euroeval.data_loading as data_loading
from euroeval.benchmarker import Benchmarker
from euroeval.data_loading import load_raw_data
from euroeval.data_models import DatasetConfig
from euroeval.exceptions import HuggingFaceHubDown, InvalidBenchmark


@pytest.mark.parametrize("raise_errors", [False, True])
def test_benchmark_does_not_repeat_exhausted_hub_retries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, raise_errors: bool
) -> None:
    """Keep the complete benchmark outage budget bounded and record no score."""
    delays: list[float] = []
    invalid_outcomes: list[object] = []

    def load(**kwargs: object) -> DatasetDict:
        """Model a persistent Hub transport failure.

        Raises:
            ConnectionError: For every dataset request.
        """
        raise ConnectionError("temporarily unavailable")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(data_loading, "load_dataset", load)
    monkeypatch.setattr(data_loading, "get_hf_token", lambda **kwargs: None)
    monkeypatch.setattr(data_loading.time, "sleep", delays.append)
    monkeypatch.setattr("euroeval.benchmarker.sleep", delays.append, raising=False)
    benchmarker = Benchmarker(
        dataset="scala-da",
        few_shot=False,
        cache_dir=str(tmp_path / "cache"),
        progress_bar=False,
        raise_errors=raise_errors,
    )

    def invalid_callback(*args: object) -> None:
        """Collect only terminal invalid outcomes, never transient outages."""
        invalid_outcomes.append(args)

    if raise_errors:
        with pytest.raises(InvalidBenchmark) as caught:
            benchmarker.benchmark(model="dummy", on_invalid_benchmark=invalid_callback)
        assert isinstance(caught.value.__cause__, HuggingFaceHubDown)
    else:
        assert (
            benchmarker.benchmark(model="dummy", on_invalid_benchmark=invalid_callback)
            == []
        )
    assert 600 <= sum(delays) <= 660
    assert benchmarker.benchmark_results == []
    assert invalid_outcomes == []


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


@pytest.mark.parametrize("recovery_after_seconds", [360, 600])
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


@pytest.mark.parametrize("link", ["__cause__", "__context__"])
def test_load_raw_data_recovers_from_wrapped_hub_outage(
    dataset_config: DatasetConfig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    link: str,
) -> None:
    """Treat a cache miss wrapping HTTP 503 as recoverable, not absent data."""
    elapsed = 0.0
    response = httpx.Response(
        status_code=503, request=httpx.Request("GET", "https://huggingface.co/test")
    )
    failure = LocalEntryNotFoundError("no cached data during outage")
    setattr(failure, link, HfHubHTTPError("unavailable", response=response))
    split = Dataset.from_dict({"text": ["ready"]})

    def load(**kwargs: object) -> DatasetDict:
        """Expose the wrapped SDK failure until the Hub recovers.

        Returns:
            The dataset available after recovery.
        """
        if elapsed < 600:
            raise failure
        return DatasetDict({"train": split, "val": split, "test": split})

    def sleep(seconds: float) -> None:
        """Advance the simulated outage clock."""
        nonlocal elapsed
        elapsed += seconds

    monkeypatch.setattr(data_loading, "load_dataset", load)
    monkeypatch.setattr(data_loading, "get_hf_token", lambda **kwargs: None)
    monkeypatch.setattr(data_loading.time, "sleep", sleep)
    result = load_raw_data(
        dataset_config=dataset_config, cache_dir=str(tmp_path), api_key=None
    )
    assert result["test"]["text"] == ["ready"]
    assert 600 <= elapsed <= 660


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

    response = httpx.Response(
        status_code=status, request=httpx.Request("GET", "https://huggingface.co/test")
    )

    def load(**kwargs: object) -> DatasetDict:
        """Model Hub responses until transient access recovers.

        Returns:
            The available dataset.

        Raises:
            HfHubHTTPError: While Hub requests remain unavailable.
        """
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


@pytest.mark.parametrize(
    "error_type",
    [
        ConnectionError,
        requests.ConnectionError,
        requests.ReadTimeout,
        httpx.ReadTimeout,
    ],
)
def test_load_raw_data_stops_after_bounded_transient_retries(
    dataset_config: DatasetConfig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    error_type: type[Exception],
) -> None:
    """Preserve causal failures and stop within the outage recovery budget."""
    failure = error_type("temporarily unavailable")
    delays: list[float] = []
    monkeypatch.setattr(
        data_loading, "load_dataset", lambda **kwargs: (_ for _ in ()).throw(failure)
    )
    monkeypatch.setattr(data_loading, "get_hf_token", lambda **kwargs: None)
    monkeypatch.setattr(data_loading.time, "sleep", delays.append)

    with pytest.raises(HuggingFaceHubDown) as caught:
        load_raw_data(
            dataset_config=dataset_config, cache_dir=str(tmp_path), api_key=None
        )
    assert caught.value.__cause__ is failure
    assert 600 <= sum(delays) <= 660


@pytest.mark.parametrize("status", [401, 403, 404])
@pytest.mark.parametrize("transient_first", [False, True])
def test_load_raw_data_stops_on_permanent_access_failure(
    dataset_config: DatasetConfig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    status: int,
    transient_first: bool,
) -> None:
    """Do not mistake permanent access failures for an ongoing Hub outage."""
    elapsed = 0.0
    response = httpx.Response(
        status_code=status, request=httpx.Request("GET", "https://huggingface.co/test")
    )
    failure = HfHubHTTPError("access denied", response=response)

    def load(**kwargs: object) -> DatasetDict:
        """Expose an optional initial outage followed by permanent denial.

        Raises:
            ConnectionError: During the optional initial outage.
        """
        if transient_first and elapsed == 0:
            raise requests.ConnectionError("temporarily unavailable")
        raise failure

    def sleep(seconds: float) -> None:
        """Advance the simulated outage clock."""
        nonlocal elapsed
        elapsed += seconds

    monkeypatch.setattr(data_loading, "load_dataset", load)
    monkeypatch.setattr(data_loading, "get_hf_token", lambda **kwargs: None)
    monkeypatch.setattr(data_loading.time, "sleep", sleep)
    with pytest.raises(InvalidBenchmark) as caught:
        load_raw_data(
            dataset_config=dataset_config, cache_dir=str(tmp_path), api_key=None
        )
    assert caught.value.__cause__ is failure
    assert elapsed <= 30 if transient_first else elapsed == 0


@pytest.mark.parametrize("status", [401, 403, 404])
def test_load_raw_data_tries_fallback_credential_before_missing_result(
    dataset_config: DatasetConfig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    status: int,
) -> None:
    """Try the second credential after auth or apparent-missing responses."""
    calls: list[str | None] = []
    response = httpx.Response(
        status_code=status, request=httpx.Request("GET", "https://huggingface.co/test")
    )

    def load(**kwargs: object) -> DatasetDict:
        """Model a dataset visible only to the fallback credential.

        Returns:
            The dataset accessible to the fallback credential.

        Raises:
            HfHubHTTPError: When the initial credential lacks access.
        """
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
