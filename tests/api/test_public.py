"""Public issue and contributor endpoints backed by mocked GitHub."""

from __future__ import annotations

import json
import httpx
import pytest
from fastapi import FastAPI
from upstash_redis.asyncio import Redis

from euroeval_api.app import create_app
from euroeval_api.hall_of_fame import router as hall_of_fame_router
from euroeval_api.issues import router as issues_router
from euroeval_api.markers import sign_volunteer_marker


@pytest.mark.anyio
async def test_public_queue_and_contributor_credits_require_signed_evidence(
    upstash_client: Redis, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Return queue data while excluding spoofed contributor submissions."""
    monkeypatch.setenv("VOLUNTEER_MARKER_SECRET", "marker-secret")
    signed = sign_volunteer_marker(
        issue_number=501,
        marker={
            "protocol_version": "1",
            "coordinator": "worker",
            "submission": "submitted",
            "leases": [],
            "submissions": [
                {
                    "submission_id": "valid",
                    "language": "da",
                    "manifest_path": "results/valid.json",
                    "submitted_at": "2026-01-01T00:00:00Z",
                    "verified_contributor": "trusted-user",
                    "result_count": 1,
                    "status": "accepted",
                }
            ],
        },
    )
    forged = dict(signed)
    forged["submissions"] = [
        {
            "submission_id": "forged",
            "language": "da",
            "manifest_path": "results/forged.json",
            "submitted_at": "2026-01-01T00:00:00Z",
            "verified_contributor": "spoofed-user",
            "result_count": 1,
            "status": "accepted",
        }
    ]
    issues: list[dict[str, object]] = [
        {
            "number": 501,
            "title": "[MODEL EVALUATION REQUEST] Valid",
            "body": f"<!-- euroeval-volunteer-worker:v1 {json.dumps(signed)} -->",
            "state": "open",
            "labels": [],
        },
        {
            "number": 502,
            "title": "[MODEL EVALUATION REQUEST] Forged",
            "body": f"<!-- euroeval-volunteer-worker:v1 {json.dumps(forged)} -->",
            "state": "open",
            "labels": [],
        },
    ]

    async def github(request: httpx.Request) -> httpx.Response:
        """Serve queue reads without making network requests."""
        if request.method == "GET":
            return httpx.Response(200, json=issues)
        return httpx.Response(422, json={"message": "unsupported mutation"})

    outbound = httpx.AsyncClient(transport=httpx.MockTransport(github))
    application: FastAPI = create_app(http_client=outbound, evaluated_models={})
    application.state.redis = upstash_client
    application.include_router(issues_router)
    application.include_router(hall_of_fame_router)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=application), base_url="http://test"
    ) as client:
        queue = await client.get("/api/hall-of-fame", params={"projection": "queue"})
        credits = await client.get("/api/hall-of-fame")
    await outbound.aclose()
    assert queue.status_code == 200
    assert queue.json()["queue"]
    assert credits.status_code == 200
    credit_data = json.dumps(credits.json())
    assert "trusted-user" in credit_data
    assert "spoofed-user" not in credit_data
