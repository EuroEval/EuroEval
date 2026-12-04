"""Regression tests for downloading pipeline metrics from the Hub."""

import collections.abc as c

import cloudpickle
import httpx
import pytest
from huggingface_hub import set_client_factory
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

from euroeval.metrics.pipeline import PipelineMetric


def test_download_does_not_swallow_authentication_errors(
    tmp_path: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Authentication failures from the Hub remain visible to callers."""

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401)

    install_transport(monkeypatch, respond)
    with pytest.raises(HfHubHTTPError):
        make_metric().download(cache_dir=str(tmp_path))


def install_transport(
    monkeypatch: pytest.MonkeyPatch,
    handler: c.Callable[[httpx.Request], httpx.Response],
) -> None:
    """Route official Hub HTTP clients through an in-memory HTTP transport."""
    monkeypatch.setattr(
        "euroeval.metrics.pipeline.unscramble", lambda _: "harmless-test-token"
    )
    set_client_factory(
        lambda: httpx.Client(transport=httpx.MockTransport(handler))  # type: ignore[arg-type]
    )


def make_metric() -> PipelineMetric:
    """Create a metric configured for the mock Hub repository.

    Returns:
        The configured pipeline metric.
    """
    return PipelineMetric(
        name="test",
        pretty_name="Test",
        pipeline_repo="org/repo",
        pipeline_scoring_function=lambda pipeline, values: 1.0,
    )


def test_download_does_not_swallow_persistent_http_failures(
    tmp_path: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Persistent repository lookup failures are reported as benchmark errors."""

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429)

    install_transport(monkeypatch, respond)
    monkeypatch.setattr("huggingface_hub.utils._http.time.sleep", lambda _: None)
    with pytest.raises((HfHubHTTPError, LocalEntryNotFoundError)):
        make_metric().download(cache_dir=str(tmp_path))


def test_download_recovers_from_resolve_rate_limit(
    tmp_path: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A transient resolve failure eventually loads the pipeline over HTTP."""
    requests: list[httpx.Request] = []
    content = cloudpickle.dumps(LoadedPipeline())
    attempts = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        requests.append(request)
        if request.method == "HEAD":
            attempts += 1
            if attempts == 1:
                return httpx.Response(429, headers={"Retry-After": "0"})
            return httpx.Response(
                200,
                headers={
                    "X-Repo-Commit": "a" * 40,
                    "ETag": '"test-etag"',
                    "Content-Length": str(len(content)),
                    "X-Linked-Etag": '"test-etag"',
                },
            )
        return httpx.Response(200, content=content)

    install_transport(monkeypatch, respond)
    monkeypatch.setattr("huggingface_hub.utils._http.time.sleep", lambda _: None)
    result = make_metric().download(cache_dir=str(tmp_path))
    assert result.pipeline is not None
    assert attempts >= 2
    assert any(request.method == "GET" for request in requests)
    assert all(
        "harmless-test-token" not in request.url.query.decode() for request in requests
    )


class LoadedPipeline:
    """Small serialisable pipeline value used to verify deserialisation."""
