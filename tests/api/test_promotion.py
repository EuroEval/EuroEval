"""Public API coverage for volunteer promotion status access."""

from __future__ import annotations

import json

import httpx
import pytest
from fastapi import FastAPI
from redis.asyncio import Redis

from euroeval_api.app import create_app


@pytest.mark.anyio
async def test_promotion_status_is_authenticated_read_only_lookup(
    native_redis_client: Redis, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Report reservation state without exposing or refreshing authority."""
    monkeypatch.setenv("VOLUNTEER_PROMOTION_SECRET", "promotion-secret")
    application: FastAPI = create_app(
        http_client=httpx.AsyncClient(), evaluated_models={}
    )
    application.state.redis = native_redis_client
    transport = httpx.ASGITransport(app=application)
    records = [
        {
            "identity": '["org/model", "dataset", false, true]',
            "canonical_path": "org_model/dataset__test__fewshot.json",
            "digest": "a" * 64,
        }
    ]
    decision = {
        "protocol_version": "volunteer-worker/v1",
        "issue_number": 12,
        "submission_id": "promotion-status-test",
        "outcome": "accepted",
        "records": records,
        "decision_digest": "d" * 64,
    }
    key = "euroeval:worker:promotion:12:promotion-status-test"
    headers = {"x-promotion-secret": "promotion-secret"}
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        absent = await client.post(
            "/api/worker/promotion-status", json=decision, headers=headers
        )
        assert absent.status_code == 200
        assert absent.json() == {
            "protocol_version": "volunteer-worker/v1",
            "status": "absent",
        }

        reservation = {
            **{
                name: decision[name]
                for name in (
                    "issue_number",
                    "submission_id",
                    "outcome",
                    "records",
                    "decision_digest",
                )
            },
            "token": "private-token",
            "decision_reviewer": "reviewer",
            "decision_created_at": "2026-01-01T00:00:00.000Z",
            "status": "reserved",
        }
        await native_redis_client.set(
            key, __import__("json").dumps(reservation), ex=300
        )
        reserved = await client.post(
            "/api/worker/promotion-status", json=decision, headers=headers
        )
        assert reserved.status_code == 200
        assert reserved.json() == {
            "protocol_version": "volunteer-worker/v1",
            "status": "reserved",
            "decision_digest": "d" * 64,
        }
        ttl_before = await native_redis_client.ttl(key)
        for overrides in (
            {"outcome": "rejected"},
            {"decision_digest": "e" * 64},
            {"records": [{**records[0], "digest": "b" * 64}]},
        ):
            response = await client.post(
                "/api/worker/promotion-status",
                json={**decision, **overrides},
                headers=headers,
            )
            assert response.status_code == 409
        assert (
            await client.post(
                "/api/worker/promotion-status",
                json=decision,
                headers={"x-promotion-secret": "wrong"},
            )
        ).status_code == 401
        assert (await client.get("/api/worker/promotion-status")).status_code == 405

        reservation["status"] = "terminal"
        await native_redis_client.set(key, json.dumps(reservation), ex=300)
        ttl_before = await native_redis_client.ttl(key)
        terminal = await client.post(
            "/api/worker/promotion-status", json=decision, headers=headers
        )
        assert terminal.status_code == 200
        assert terminal.json()["status"] == "terminal"
        assert "token" not in terminal.json()
        stored = await native_redis_client.get(key)
        assert stored is not None
        assert json.loads(stored)["status"] == "terminal"
        assert await native_redis_client.ttl(key) <= ttl_before
