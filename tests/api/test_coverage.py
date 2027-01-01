"""Canonical result coverage behavior using mocked bucket HTTP responses."""

import asyncio

import httpx
import pytest
from fastapi import HTTPException

from euroeval_api.coverage import read_coverage

MODEL = "org/model"
REVISION = "a" * 40
SUFFIX = '["dataset",true,true]'
SUFFIXES = [SUFFIX, '["other",true,true]']


@pytest.fixture(autouse=True)
def canonical_bucket_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep canonical coverage tests independent of local staging configuration.

    Args:
        monkeypatch:
            Pytest fixture isolating the process environment.
    """
    monkeypatch.delenv("HF_STAGING_BUCKET", raising=False)


@pytest.mark.anyio
async def test_cancellation_propagates_from_canonical_lookup() -> None:
    """Do not turn cancellation during a canonical read into an unavailable error."""

    async def cancel(_: httpx.Request) -> httpx.Response:
        """Cancel the outbound canonical result read.

        Raises:
            CancelledError: The simulated caller cancellation.
        """
        raise asyncio.CancelledError

    async with httpx.AsyncClient(transport=httpx.MockTransport(cancel)) as client:
        with pytest.raises(asyncio.CancelledError):
            await read_coverage(http=client, identity_suffixes=[SUFFIX], model_id=MODEL)


@pytest.mark.anyio
async def test_coverage_accepts_historical_record_without_revision() -> None:
    """Reuse historical canonical results that predate revision metadata."""
    historical = record(version="0.2.1")
    model = historical["model_info"]
    assert isinstance(model, dict)
    model.pop("revision")

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=historical))
    ) as client:
        result = await read_coverage(
            http=client, identity_suffixes=[SUFFIX], model_id=MODEL
        )
    assert result["covered_identity_suffixes"] == [SUFFIX]


def record(
    *, dataset: str = "dataset", revision: str = REVISION, version: str = "1.2.0"
) -> dict[str, object]:
    """Create a canonical result with the requested persisted identity.

    Returns:
        Canonical result record.
    """
    return {
        "schema_version": "0.3.0",
        "model_info": {"id": MODEL, "revision": revision},
        "eval_library": {
            "name": "euroeval",
            "version": version,
            "additional_details": {
                "dataset": dataset,
                "validation_split": True,
                "few_shot": True,
            },
        },
        "evaluation_results": [],
    }


@pytest.mark.anyio
async def test_coverage_checks_each_runtime_identity() -> None:
    """Report reusable suffixes without changing the worker's original plan."""
    paths: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if "dataset__val__fewshot.json" in request.url.path:
            return httpx.Response(200, json=record())
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        result = await read_coverage(
            http=client, identity_suffixes=SUFFIXES, model_id=MODEL
        )
    assert result["covered_identity_suffixes"] == [SUFFIX]
    assert len(paths) == 2


@pytest.mark.anyio
async def test_coverage_is_cross_revision_and_version() -> None:
    """Reuse canonical results across producer revisions and EuroEval versions."""
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=record(revision="b" * 40))
        )
    ) as client:
        result = await read_coverage(
            http=client, identity_suffixes=SUFFIXES, model_id=MODEL
        )
    assert result["covered_identity_suffixes"] == [SUFFIX]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("stored_model", "stored_revision", "covered"),
    [
        ("org/model@release-a", "release-a", True),
        ("org/model@release-b", "release-b", False),
        (MODEL, "main", False),
    ],
)
async def test_coverage_keeps_explicit_revision_identities_distinct(
    stored_model: str, stored_revision: str, covered: bool
) -> None:
    """Only reuse results for the explicitly selected non-main model identity.

    Args:
        stored_model: Model identity in the canonical result.
        stored_revision: Producer revision metadata in the canonical result.
        covered: Whether the result belongs to the requested revision identity.
    """
    canonical = record()
    canonical["model_info"] = {"id": stored_model, "revision": stored_revision}
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=canonical))
    ) as client:
        result = await read_coverage(
            http=client, identity_suffixes=[SUFFIX], model_id="org/model@release-a"
        )
    assert result["covered_identity_suffixes"] == ([SUFFIX] if covered else [])


@pytest.mark.anyio
@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, content=b"not-json"),
        httpx.Response(200, json=record(version="invalid")),
        httpx.Response(503),
        httpx.Response(200, content=b"{}", headers={"content-length": str(2_000_000)}),
    ],
)
async def test_untrustworthy_canonical_results_fail_closed(
    response: httpx.Response,
) -> None:
    """Reject malformed, stale, oversized, or unavailable canonical results."""

    async def respond(_: httpx.Request) -> httpx.Response:
        return response

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        with pytest.raises(HTTPException) as error:
            await read_coverage(http=client, identity_suffixes=[SUFFIX], model_id=MODEL)
    assert error.value.status_code == 503
