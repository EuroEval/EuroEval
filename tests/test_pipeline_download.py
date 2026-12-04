"""HTTP regression tests for single-file pipeline metric downloads."""

import collections.abc as c
import time
from pathlib import Path

import cloudpickle
import httpx
import pytest
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from euroeval.metrics.pipeline import PipelineMetric

# These HTTP integration tests exercise the modern SDK's native retry policy.
# Older supported SDKs use requests instead of HTTPX.
pytest.importorskip("huggingface_hub", minversion="1.28.0")


@pytest.fixture
def pipeline_content() -> bytes:
    """Serialise a real fitted pipeline with an independently known output.

    Returns:
        A pipeline mapping the input 3 to the standardised value 1.
    """
    pipeline = Pipeline(steps=[("scale", StandardScaler())])
    pipeline.fit(X=[[1.0], [3.0]])
    return cloudpickle.dumps(obj=pipeline)


@pytest.mark.parametrize(
    "status_code", [401, 429], ids=["unauthorised", "rate-limited"]
)
def test_download_reports_persistent_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hub_transport: c.Callable,
    status_code: int,
) -> None:
    """Persistent failures remain visible instead of producing a missing score.

    Args:
        tmp_path:
            An empty download cache.
        monkeypatch:
            Fixture restoring the public clock after the test.
        hub_transport:
            Scoped in-memory Hub transport installer.
        status_code:
            The persistent HTTP failure to simulate.
    """
    hub_transport(lambda request: httpx.Response(status_code=status_code))
    monkeypatch.setattr(time, "sleep", lambda _: None)
    with pytest.raises((HfHubHTTPError, LocalEntryNotFoundError)):
        make_metric().download(cache_dir=str(tmp_path))


@pytest.fixture
def hub_transport(
    monkeypatch: pytest.MonkeyPatch,
) -> c.Callable[[c.Callable[[httpx.Request], httpx.Response]], None]:
    """Install a scoped transport without replacing the SDK's shared client.

    Args:
        monkeypatch:
            Fixture restoring HTTP transport and credential changes after the test.

    Returns:
        A function installing an in-memory Hub response handler.
    """
    monkeypatch.setattr(
        "euroeval.metrics.pipeline.unscramble", lambda _: "harmless-test-token"
    )

    def install(handler: c.Callable[[httpx.Request], httpx.Response]) -> None:
        """Replace HTTP requests with the supplied response handler.

        Args:
            handler:
                Function modelling the Hub's HTTP responses.
        """
        transport = httpx.MockTransport(handler=handler)

        def handle_request(
            self: httpx.HTTPTransport, request: httpx.Request
        ) -> httpx.Response:
            """Dispatch a request through the in-memory HTTP transport.

            Args:
                self:
                    The original HTTP transport.
                request:
                    The outgoing HTTP request.

            Returns:
                The simulated HTTP response.
            """
            return transport.handle_request(request=request)

        monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle_request)

    return install


def make_metric() -> PipelineMetric:
    """Create a metric with a non-default pipeline filename.

    Returns:
        A metric configured to load the simulated Hub artifact.
    """
    return PipelineMetric(
        name="test",
        pretty_name="Test",
        pipeline_repo="org/repo",
        pipeline_file_name="scoring-model.pkl",
        pipeline_scoring_function=lambda pipeline, values: 1.0,
    )


def test_download_uses_cached_pipeline_when_resolver_is_rate_limited(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hub_transport: c.Callable,
    pipeline_content: bytes,
) -> None:
    """A previously downloaded artifact remains available during a rate limit.

    Args:
        tmp_path:
            The cache shared by the two metric instances.
        monkeypatch:
            Fixture restoring the public clock after the test.
        hub_transport:
            Scoped in-memory Hub transport installer.
        pipeline_content:
            The serialised fitted pipeline.
    """
    hub_transport(lambda request: pipeline_response(request, pipeline_content))
    make_metric().download(cache_dir=str(tmp_path))
    hub_transport(lambda request: httpx.Response(status_code=429))
    monkeypatch.setattr(time, "sleep", lambda _: None)
    metric = make_metric().download(cache_dir=str(tmp_path))
    assert metric.pipeline is not None
    assert metric.pipeline.transform(X=[[3.0]]).tolist() == [[1.0]]


def pipeline_response(request: httpx.Request, content: bytes) -> httpx.Response:
    """Model metadata, a rate-limited tree listing, and one downloadable artifact.

    Args:
        request:
            The outgoing HTTP request.
        content:
            The serialised scikit-learn pipeline.

    Returns:
        A Hub response for the requested resource.
    """
    path = request.url.path
    if path == "/api/models/org/repo/revision/main":
        return httpx.Response(
            status_code=200,
            json={
                "id": "org/repo",
                "sha": "a" * 40,
                "siblings": [{"rfilename": "scoring-model.pkl"}],
            },
        )
    if path.startswith("/api/models/org/repo/tree/"):
        return httpx.Response(status_code=429, headers={"RateLimit": '"api";r=0;t=153'})
    assert path == "/org/repo/resolve/main/scoring-model.pkl"
    assert request.method in {"HEAD", "GET"}
    return httpx.Response(
        status_code=200,
        headers={
            "X-Repo-Commit": "a" * 40,
            "ETag": '"test-etag"',
            "Content-Length": str(len(content)),
        },
        content=content if request.method == "GET" else b"",
    )


@pytest.mark.parametrize(
    ("headers", "cooldown"),
    [({"Retry-After": "3"}, 3), ({"RateLimit": '"resolvers";r=0;t=153'}, 153)],
    ids=["retry-after", "hub-rate-limit"],
)
def test_download_waits_for_resolve_rate_limit_before_recovering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hub_transport: c.Callable,
    pipeline_content: bytes,
    headers: dict[str, str],
    cooldown: int,
) -> None:
    """Resolver rate limits use the SDK's header-aware retry before loading.

    Args:
        tmp_path:
            An empty download cache.
        monkeypatch:
            Fixture restoring the public clock after the test.
        hub_transport:
            Scoped in-memory Hub transport installer.
        pipeline_content:
            The serialised fitted pipeline.
        headers:
            The Hub's cooldown response headers.
        cooldown:
            Minimum required wait before the retry.
    """
    head_attempts = 0
    delays: list[float] = []

    def respond(request: httpx.Request) -> httpx.Response:
        """Rate-limit the initial lookup and first retry, then serve the file.

        Args:
            request:
                The outgoing HTTP request.

        Returns:
            A rate-limit response or the requested artifact.
        """
        nonlocal head_attempts
        if request.method == "HEAD":
            head_attempts += 1
            if head_attempts <= 2:
                return httpx.Response(status_code=429, headers=headers)
        return pipeline_response(request=request, content=pipeline_content)

    hub_transport(respond)
    monkeypatch.setattr(time, "sleep", delays.append)
    metric = make_metric().download(cache_dir=str(tmp_path))
    assert metric.pipeline is not None
    assert metric.pipeline.transform(X=[[3.0]]).tolist() == [[1.0]]
    assert delays and delays[0] >= cooldown


def test_download_works_when_repository_tree_api_is_rate_limited(
    tmp_path: Path, hub_transport: c.Callable, pipeline_content: bytes
) -> None:
    """The configured pipeline loads despite the tree API's exhausted quota.

    Args:
        tmp_path:
            An empty download cache.
        hub_transport:
            Scoped in-memory Hub transport installer.
        pipeline_content:
            The serialised fitted pipeline.
    """
    hub_transport(lambda request: pipeline_response(request, pipeline_content))
    metric = make_metric()
    assert metric.download(cache_dir=str(tmp_path)) is metric
    assert metric.pipeline is not None
    assert metric.pipeline.transform(X=[[3.0]]).tolist() == [[1.0]]
