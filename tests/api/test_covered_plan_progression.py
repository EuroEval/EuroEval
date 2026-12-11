"""Canonical-only runtime work advances the public queue without submissions."""

from __future__ import annotations

import hashlib
import json

import httpx
import pytest
from redis.asyncio import Redis

from euroeval_api.app import create_app
from euroeval_api.dependencies import PROTOCOL_VERSION
from euroeval_api.markers import parse_volunteer_marker


@pytest.mark.anyio
@pytest.mark.parametrize("invalidation", ["canonical_removed", "runtime_changed"])
async def test_verified_canonical_plan_advances_then_invalidates(
    native_redis_client: Redis,
    valid_app_configuration: None,
    monkeypatch: pytest.MonkeyPatch,
    invalidation: str,
) -> None:
    """Skip covered Latvian, select Lithuanian, and reconsider changed evidence.

    Args:
        native_redis_client: Disposable real Redis instance.
        valid_app_configuration: Synthetic complete GitHub App settings.
        monkeypatch: Isolated provider configuration.
        invalidation: Remove canonical evidence or change runtime provenance.
    """
    monkeypatch.setenv("VOLUNTEER_MARKER_SECRET", "covered-plan-marker")
    monkeypatch.setenv("GITHUB_TOKEN", "covered-plan-github")
    monkeypatch.setenv("EUROEVAL_VERSION", "99.0.0")
    monkeypatch.delenv("HF_STAGING_BUCKET", raising=False)
    credential = "covered-plan-worker"
    await native_redis_client.set(
        name="euroeval:worker:credential:"
        + hashlib.sha256(credential.encode()).hexdigest(),
        value=json.dumps({"contributor": "Alice", "grant_mode": "app"}),
    )
    issue = {
        "number": 42,
        "title": "[MODEL EVALUATION REQUEST] org/model",
        "body": "- [x] Baltic languages (Latvian, Lithuanian)",
        "state": "open",
        "labels": [],
        "assignees": [],
    }
    canonical = {
        "sentiment-lv__test__zeroshot.json": {
            "schema_version": "0.3.0",
            "model_info": {"id": "org/model", "revision": "main"},
            "eval_library": {
                "name": "euroeval",
                "version": "99.0.0",
                "additional_details": {
                    "dataset": "sentiment-lv",
                    "validation_split": False,
                    "few_shot": False,
                },
            },
            "evaluation_results": [{"evaluation_name": "accuracy"}],
        }
    }

    def provider(request: httpx.Request) -> httpx.Response:
        """Serve mutable ownership and canonical evidence with actual HTTP contracts.

        Args:
            request: Injected provider operation.

        Returns:
            Fresh issue state, safe model metadata, or current canonical bytes.

        Raises:
            AssertionError: If unexpected staging or provider work is attempted.
        """
        path = request.url.path
        if path == "/repos/EuroEval/EuroEval/issues":
            return httpx.Response(200, json=[issue])
        if path == "/repos/EuroEval/EuroEval/issues/42":
            if request.method == "PATCH":
                issue["body"] = json.loads(request.content)["body"]
            return httpx.Response(200, json=issue)
        if path == "/repos/EuroEval/EuroEval/issues/42/assignees":
            logins = json.loads(request.content)["assignees"]
            issue["assignees"] = (
                [{"login": login} for login in logins]
                if request.method == "POST"
                else []
            )
            return httpx.Response(200, json=issue)
        if path == "/api/models/org/model":
            return httpx.Response(
                200,
                json={
                    "id": "org/model",
                    "private": False,
                    "gated": False,
                    "pipeline_tag": "fill-mask",
                    "siblings": [
                        {"rfilename": "model.safetensors", "size": 100},
                        {"rfilename": "config.json", "size": 10},
                    ],
                },
            )
        if path == "/org/model/raw/main/config.json":
            return httpx.Response(
                200,
                json={
                    "model_type": "bert",
                    "architectures": ["BertForMaskedLM"],
                    "is_encoder_decoder": False,
                },
            )
        if path.startswith("/buckets/EuroEval/results/resolve/"):
            record = canonical.get(path.rsplit("/", 1)[1])
            return (
                httpx.Response(404)
                if record is None
                else httpx.Response(200, json=record)
            )
        raise AssertionError(f"Unexpected provider operation: {request.method} {path}")

    claim_fields = {
        "protocol_version": PROTOCOL_VERSION,
        "capabilities": ["runtime_plan_v1"],
        "euroeval_version": "99.0.0",
        "worker_version": "1.0.0",
        "hardware": {
            "architecture": "amd64",
            "free_disk_bytes": 1_000_000,
            "gpu_memory_utilisation": 0.8,
            "selected_gpu_index": 0,
            "selected_gpu_uuid": "gpu",
            "gpus": [
                {
                    "index": 0,
                    "name": "GPU",
                    "uuid": "gpu",
                    "free_memory_bytes": 1_000_000,
                    "total_memory_bytes": 1_000_000,
                }
            ],
        },
    }
    async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as outbound:
        app = create_app(http_client=outbound, evaluated_models={})
        app.state.redis = native_redis_client
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://covered.test",
            headers={"Authorization": f"Bearer {credential}"},
        ) as client:
            first = await client.post("/api/worker/claim", json=claim_fields)
            assert first.status_code == 200, first.text
            assert first.json()["language"] == "lv"
            covered = await client.post(
                "/api/worker/plan",
                json={
                    "protocol_version": PROTOCOL_VERSION,
                    "lease_id": first.json()["lease_id"],
                    "applicable_identity_suffixes": ['["sentiment-lv",false,false]'],
                },
            )
            assert covered.status_code == 409, covered.text
            assert covered.json()["code"] == "already_covered"
            released = await client.post(
                "/api/worker/release",
                json={
                    "protocol_version": PROTOCOL_VERSION,
                    "lease_id": first.json()["lease_id"],
                    "reason": "already_covered",
                },
            )
            assert released.status_code == 200, released.text
            next_work = await client.post("/api/worker/claim", json=claim_fields)
            assert next_work.status_code == 200, next_work.text
            assert next_work.json()["language"] == "lt"
            released = await client.post(
                "/api/worker/release",
                json={
                    "protocol_version": PROTOCOL_VERSION,
                    "lease_id": next_work.json()["lease_id"],
                    "reason": "cancelled",
                },
            )
            assert released.status_code == 200, released.text
            if invalidation == "canonical_removed":
                canonical.clear()
            else:
                claim_fields["euroeval_version"] = "100.0.0"
            reconsidered = await client.post("/api/worker/claim", json=claim_fields)
            assert reconsidered.status_code == 200, reconsidered.text
            assert reconsidered.json()["language"] == "lv"
    marker = parse_volunteer_marker(body=issue["body"])
    assert marker is not None
    assert not marker.get("submissions")
    assert not marker.get("completed_languages")
