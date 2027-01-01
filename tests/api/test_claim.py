"""Public HTTP outcomes for worker claim affinity."""

from __future__ import annotations

import hashlib
import json

import httpx
import pytest
from conftest import AppGrantProvider
from redis.asyncio import Redis

from euroeval_api.app import create_app
from euroeval_api.dependencies import PROTOCOL_VERSION
from euroeval_api.markers import render_volunteer_marker, sign_volunteer_marker
from euroeval_worker.types import lease_from_dict

_HARDWARE = {
    "architecture": "amd64",
    "free_disk_bytes": 0,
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
}


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("scenario", "expected_order"),
    [
        ("recent own work", ["org/model-3", "org/model-2", "org/model-1"]),
        ("unsigned", ["org/model-1", "org/model-2", "org/model-3"]),
        ("forged", ["org/model-1", "org/model-2", "org/model-3"]),
        ("foreign", ["org/model-1", "org/model-2", "org/model-3"]),
        ("no history", ["org/model-1", "org/model-2", "org/model-3"]),
    ],
)
async def test_claim_preserves_no_work_and_affinity_priority(
    scenario: str,
    expected_order: list[str],
    native_redis_client: Redis,
    valid_app_configuration: None,
    app_grant_provider: AppGrantProvider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inspect candidates in signed own-work order without claiming diskless work."""
    monkeypatch.setenv("VOLUNTEER_MARKER_SECRET", "marker-secret")
    monkeypatch.setenv("VOLUNTEER_WORKER_IMAGE_DIGEST", "sha256:image")
    monkeypatch.setenv("EUROEVAL_VERSION", "1.0.0")
    monkeypatch.setenv("VOLUNTEER_WORKER_VERSION", "1.0.0")
    monkeypatch.setenv("GITHUB_TOKEN", "github-token")
    issues = [
        {
            "number": number,
            "title": f"[MODEL EVALUATION REQUEST] org/model-{number}",
            "body": (
                "### Model ID\n\n"
                f"org/model-{number}\n\n"
                "- [x] Scandinavian languages (Danish, Faroese, Icelandic, "
                "Norwegian, Swedish)"
            ),
            "state": "open",
            "assignees": [],
        }
        for number in (1, 2, 3)
    ]
    for issue_number, issue in enumerate(issues[1:], start=2):
        if scenario == "no history" or (
            issue_number == 2 and scenario != "recent own work"
        ):
            continue
        marker = sign_volunteer_marker(
            issue_number=issue_number,
            marker={
                "protocol_version": "volunteer-worker/v1",
                "coordinator": "coordinator",
                "submission": "submitted",
                "leases": [],
                "submissions": [
                    {
                        "submission_id": "done",
                        "language": "sv",
                        "manifest_path": "manifests/sv.json",
                        "submitted_at": (
                            "2026-11-20T18:00:00Z"
                            if issue_number == 3
                            else "2026-11-19T18:00:00Z"
                        ),
                        "verified_contributor": (
                            "bob" if scenario == "foreign" else "alice"
                        ),
                        "result_count": 1,
                        "status": "accepted",
                        "ownership_mode": "public",
                    }
                ],
            },
        )
        if scenario == "unsigned":
            marker.pop("signature", None)
        elif scenario == "forged":
            marker["signature"] = "forged"
        issue["body"] += "\n" + render_volunteer_marker(marker)

    await app_grant_provider.retain(
        redis=native_redis_client, credential="credential", contributor="alice"
    )
    inspected: list[str] = []

    async def provider(request: httpx.Request) -> httpx.Response:
        """Serve the bounded GitHub and Hub reads used by claim discovery.

        Args:
            request: Outbound provider request.

        Returns:
            Mock provider response.
        """
        if "/repos/EuroEval/EuroEval/issues?" in str(request.url):
            return httpx.Response(200, json=issues)
        if "huggingface.co/api/models/" in str(request.url):
            model_id = request.url.path.split("/api/models/")[1]
            inspected.append(model_id)
            return httpx.Response(
                200,
                json={
                    "id": model_id,
                    "private": False,
                    "gated": False,
                    "siblings": [
                        {"rfilename": "model.safetensors", "size": 100},
                        {"rfilename": "config.json", "size": 10},
                    ],
                },
            )
        return app_grant_provider(request)

    outbound = httpx.AsyncClient(transport=httpx.MockTransport(provider))
    app = create_app(http_client=outbound)
    app.state.redis = native_redis_client
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="https://euroeval.test"
    ) as client:
        response = await client.post(
            "/api/worker/claim",
            headers={"Authorization": "Bearer credential"},
            json={
                "protocol_version": PROTOCOL_VERSION,
                "capabilities": ["runtime_plan_v1"],
                "worker_version": "1.0.0",
                "hardware": _HARDWARE,
            },
        )
    await outbound.aclose()
    assert response.status_code == 200, response.text
    assert response.json() == {
        "protocol_version": PROTOCOL_VERSION,
        "status": "no_work",
    }
    assert inspected == expected_order


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("failure", "expected_status"),
    [("revoked", 401), ("installation", 503), ("provider", 503)],
)
async def test_claim_rejects_unusable_authority_before_allocating_work(
    native_redis_client: Redis,
    app_grant_provider: AppGrantProvider,
    failure: str,
    expected_status: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Require renewed user authority without confusing provider/configuration errors.

    Args:
        native_redis_client: Isolated native authority store.
        app_grant_provider: Stateful synthetic GitHub authority.
        failure: Authority failure observed before claim discovery.
        expected_status: Public response distinguishing user and maintainer remedies.
        monkeypatch: Isolated broker signing and provenance settings.
    """
    monkeypatch.setenv("VOLUNTEER_MARKER_SECRET", "marker-secret")
    monkeypatch.setenv("EUROEVAL_VERSION", "1.0.0")
    await app_grant_provider.retain(
        redis=native_redis_client, credential="credential", contributor="alice"
    )
    if failure == "revoked":
        app_grant_provider.revoked.add("access-credential")
    elif failure == "installation":
        app_grant_provider.permissions = {"issues": "read", "metadata": "read"}
    else:
        app_grant_provider.user_status = 503
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(app_grant_provider)
    ) as outbound:
        app = create_app(http_client=outbound)
        app.state.redis = native_redis_client
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="https://euroeval.test"
        ) as client:
            response = await client.post(
                "/api/worker/claim",
                headers={"Authorization": "Bearer credential"},
                json={
                    "protocol_version": PROTOCOL_VERSION,
                    "worker_version": "1.0.0",
                    "hardware": _HARDWARE,
                },
            )
    assert response.status_code == expected_status, response.text
    if failure == "revoked":
        assert response.json()["code"] == "github_grant_invalid"


@pytest.mark.anyio
@pytest.mark.parametrize("infer_causal", [False, True])
async def test_claim_resolves_candidate_metadata(
    infer_causal: bool,
    native_redis_client: Redis,
    valid_app_configuration: None,
    app_grant_provider: AppGrantProvider,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Lease inferred causal models or skip invalid metadata for a later candidate.

    Args:
        infer_causal: Whether the first candidate has inferable causal metadata.
        native_redis_client: Isolated native authority store.
        valid_app_configuration: Synthetic GitHub App settings.
        app_grant_provider: Stateful synthetic GitHub authority.
        monkeypatch: Isolated broker signing and provenance settings.
        caplog: Captured application diagnostics.
    """
    monkeypatch.setenv("VOLUNTEER_MARKER_SECRET", "marker-secret")
    monkeypatch.setenv("EUROEVAL_VERSION", "1.0.0")
    monkeypatch.setenv("GITHUB_TOKEN", "github-token")
    await app_grant_provider.retain(
        redis=native_redis_client, credential="credential", contributor="alice"
    )
    issues = [
        {
            "number": number,
            "title": f"[MODEL EVALUATION REQUEST] org/model-{number}",
            "body": f"### Model ID\n\norg/model-{number}\n\n"
            "- [x] Scandinavian languages (Danish, Faroese, Icelandic, "
            "Norwegian, Swedish)",
            "state": "open",
            "assignees": [],
        }
        for number in (1, 2)
    ]

    async def provider(request: httpx.Request) -> httpx.Response:
        """Serve provider metadata for the public claim workflow.

        Args:
            request: Outbound GitHub or Hugging Face request.

        Returns:
            Synthetic response matching that provider's metadata contract.
        """
        if "/repos/EuroEval/EuroEval/issues?" in str(request.url):
            return httpx.Response(200, json=issues)
        issue_index = 0 if infer_causal else 1
        if request.url.path.endswith(f"/issues/{issue_index + 1}"):
            if request.method == "PATCH":
                issues[issue_index]["body"] = json.loads(request.content)["body"]
            return httpx.Response(200, json=issues[issue_index])
        if "huggingface.co/api/models/" in str(request.url):
            model_id = request.url.path.split("/api/models/")[1]
            response = {
                "id": model_id,
                "private": False,
                "gated": False,
                "siblings": [{"rfilename": "model.safetensors", "size": 100}],
            }
            if model_id != "org/model-1":
                response["pipeline_tag"] = "text-classification"
            return httpx.Response(200, json=response)
        if "huggingface.co/org/model-1/raw/main/config.json" in str(request.url):
            config = (
                {"model_type": "llama", "architectures": ["LlamaForCausalLM"]}
                if infer_causal
                else {"model_type": "bert"}
            )
            return httpx.Response(200, json=config)
        if "huggingface.co/org/model-2/raw/main/config.json" in str(request.url):
            return httpx.Response(
                200, json={"model_type": "bert", "architectures": ["BertModel"]}
            )
        return app_grant_provider(request)

    outbound = httpx.AsyncClient(transport=httpx.MockTransport(provider))
    app = create_app(http_client=outbound)
    app.state.redis = native_redis_client
    hardware = {**_HARDWARE, "free_disk_bytes": 1_000_000}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="https://euroeval.test"
    ) as client:
        response = await client.post(
            "/api/worker/claim",
            headers={"Authorization": "Bearer credential"},
            json={
                "protocol_version": PROTOCOL_VERSION,
                "capabilities": ["runtime_plan_v1"],
                "worker_version": "1.0.0",
                "hardware": hardware,
            },
        )
    await outbound.aclose()
    assert response.status_code == 200, response.text
    lease = lease_from_dict(data=response.json())
    assert lease.model_id == ("org/model-1" if infer_causal else "org/model-2")
    assert lease.model_metadata is not None
    if infer_causal:
        assert lease.model_type == "generative"
        assert lease.model_metadata.pipeline_tag == "text-generation"
    else:
        assert any("org/model-1" in record.message for record in caplog.records)


@pytest.mark.anyio
async def test_partial_github_app_configuration_stops_claim_before_provider_mutation(
    native_redis_client: Redis, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject partial App authority before making any outbound provider request."""
    for name in (
        "VOLUNTEER_GITHUB_APP_CLIENT_ID",
        "VOLUNTEER_GITHUB_APP_CLIENT_SECRET",
        "VOLUNTEER_GITHUB_APP_ID",
        "VOLUNTEER_GITHUB_APP_PRIVATE_KEY",
        "VOLUNTEER_GITHUB_APP_INSTALLATION_ID",
        "VOLUNTEER_GITHUB_APP_REPOSITORY_ID",
        "VOLUNTEER_GITHUB_APP_TOKEN_ENCRYPTION_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("VOLUNTEER_GITHUB_APP_ID", "12345")
    digest = hashlib.sha256(b"credential").hexdigest()
    await native_redis_client.set(
        f"euroeval:worker:credential:{digest}",
        json.dumps({"contributor": "alice", "grant_mode": "app"}),
    )
    requests: list[httpx.Request] = []

    async def provider(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(500)

    outbound = httpx.AsyncClient(transport=httpx.MockTransport(provider))
    app = create_app(http_client=outbound)
    app.state.redis = native_redis_client
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="https://euroeval.test"
    ) as client:
        response = await client.post(
            "/api/worker/claim",
            headers={"Authorization": "Bearer credential"},
            json={
                "protocol_version": PROTOCOL_VERSION,
                "capabilities": ["runtime_plan_v1"],
                "worker_version": "1.0.0",
                "hardware": _HARDWARE,
            },
        )
    await outbound.aclose()
    assert response.status_code == 503
    assert requests == []
