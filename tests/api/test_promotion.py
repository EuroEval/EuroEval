"""Public API coverage for volunteer promotion status access."""

from __future__ import annotations

import httpx
import pytest
from fastapi import FastAPI
from upstash_redis.asyncio import Redis

from euroeval_api.app import create_app


@pytest.mark.anyio
async def test_promotion_secret_is_required_for_worker_auth_routes(
    upstash_client: Redis, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Worker promotion endpoints reject missing and incorrect bearer authority."""
    monkeypatch.setenv("VOLUNTEER_PROMOTION_SECRET", "promotion-secret")
    application: FastAPI = create_app(
        http_client=httpx.AsyncClient(), evaluated_models={}
    )
    application.state.redis = upstash_client
    transport = httpx.ASGITransport(app=application)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        unauthorised = await client.post("/api/worker/promotion-status", json={})
        incorrect = await client.post(
            "/api/worker/promotion-status",
            headers={"x-promotion-secret": "wrong"},
            json={},
        )
    assert unauthorised.status_code in {401, 403, 404}
    assert incorrect.status_code in {401, 403, 404}
