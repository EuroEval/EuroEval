"""Canonical result coverage behavior using mocked bucket HTTP responses."""

import asyncio
import typing as t

import httpx
import pytest
from fastapi import HTTPException

from euroeval_api.coverage import narrow_coverage
from euroeval_api.policy import TrustedScope

MODEL = "org/model"
REVISION = "a" * 40
SUFFIX = '["dataset",true,true]'
SCOPE = t.cast(
    TrustedScope, {"allowed_identity_suffix_sets": [[SUFFIX, '["other",true,true]']]}
)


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
            await narrow_coverage(
                http=client,
                scope=t.cast(
                    TrustedScope, {"allowed_identity_suffix_sets": [[SUFFIX]]}
                ),
                model_id=MODEL,
                revision=REVISION,
                requested_version="1.0.0",
            )


@pytest.mark.anyio
async def test_coverage_is_cross_revision_and_version() -> None:
    """Reuse canonical results across producer revisions and EuroEval versions."""
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=record(revision="b" * 40))
        )
    ) as client:
        result = await narrow_coverage(
            http=client,
            scope=SCOPE,
            model_id=MODEL,
            revision=REVISION,
            requested_version="1.0.0",
        )
    assert result["covered_identity_suffixes"] == [SUFFIX]
    assert (
        result["allowed_identity_suffix_sets"] == SCOPE["allowed_identity_suffix_sets"]
    )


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
async def test_narrow_coverage_preserves_alternatives_and_reports_coverage() -> None:
    """Report reusable suffixes without changing the worker's original plan."""
    paths: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if "dataset__val__fewshot.json" in request.url.path:
            return httpx.Response(200, json=record())
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        result = await narrow_coverage(
            http=client,
            scope=SCOPE,
            model_id=MODEL,
            revision=REVISION,
            requested_version="1.0.0",
        )
    assert result["covered_identity_suffixes"] == [SUFFIX]
    assert (
        result["allowed_identity_suffix_sets"] == SCOPE["allowed_identity_suffix_sets"]
    )
    assert (
        result["original_identity_suffix_sets"] == SCOPE["allowed_identity_suffix_sets"]
    )
    assert len(paths) == 2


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
            await narrow_coverage(
                http=client,
                scope=t.cast(
                    TrustedScope, {"allowed_identity_suffix_sets": [[SUFFIX]]}
                ),
                model_id=MODEL,
                revision=REVISION,
                requested_version="1.0.0",
            )
    assert error.value.status_code == 503
