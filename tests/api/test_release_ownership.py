"""Public HTTP coverage for worker release assignment cleanup."""

from __future__ import annotations

import hashlib
import json

import httpx
import pytest
from redis.asyncio import Redis

from euroeval_api.app import create_app
from euroeval_api.dependencies import PROTOCOL_VERSION
from euroeval_api.github import GithubIssue
from euroeval_api.leases import Lease
from euroeval_api.markers import (
    parse_volunteer_marker,
    replace_volunteer_marker,
    sign_volunteer_marker,
    verify_volunteer_marker,
)
from euroeval_api.state import get_lease_by_id, put_lease, worker_declined


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("reason", "public_assignees", "deletion", "concurrent"),
    [
        ("unsafe_model", ["worker-login"], "applied", False),
        ("user_cancelled", [], "applied", False),
        ("user_cancelled", [], "silent_noop", False),
        ("user_cancelled", [], "lost_response", False),
        ("user_cancelled", [], "applied", True),
    ],
)
async def test_release_removes_only_owned_assignment(
    native_redis_client: Redis,
    valid_app_configuration: None,
    monkeypatch: pytest.MonkeyPatch,
    reason: str,
    public_assignees: list[str],
    deletion: str,
    concurrent: bool,
) -> None:
    """Release worker assignment while retaining manual assignment and fence."""
    monkeypatch.setenv("GITHUB_TOKEN", "test-github")
    monkeypatch.setenv("VOLUNTEER_MARKER_SECRET", "marker-secret")
    credential = "release-credential"
    alternate_credential = "alternate-release-credential"
    for worker_credential in (credential, alternate_credential):
        await native_redis_client.set(
            name="euroeval:worker:credential:"
            + hashlib.sha256(worker_credential.encode()).hexdigest(),
            value=json.dumps({"contributor": "worker-login", "grant_mode": "app"}),
        )
    lease = Lease(
        lease_id="release-lease",
        issue_number=741,
        language="da",
        worker="worker-id",
        contributor="worker-login",
        ownership_mode="public",
        expires_at="2099-01-01T00:00:00Z",
        model_id="org/model",
        model_revision="a" * 40,
        model_type="encoder",
        model_metadata={
            "architectures": [],
            "is_encoder_decoder": False,
            "model_type": "encoder",
            "pipeline_tag": "text-classification",
        },
        euroeval_version="1.0",
        worker_version="1.0",
        image_digest="sha256:" + "a" * 64,
        gpu_memory_utilisation=0.8,
        selected_gpu_index=0,
        selected_gpu_uuid="gpu",
        record_revision_required=True,
        expected_scope={
            "policy_version": "test",
            "language_group": "Scandinavian",
            "task_groups": ["classification"],
            "warnings": [],
        },
    )
    assert await put_lease(redis=native_redis_client, lease=lease)
    other: Lease = {**lease, "lease_id": "same-user-concurrent", "language": "sv"}
    if concurrent:
        assert await put_lease(redis=native_redis_client, lease=other)
    marker = sign_volunteer_marker(
        issue_number=741,
        marker={
            "protocol_version": PROTOCOL_VERSION,
            "coordinator": "coordinator",
            "submission": "active",
            "public_assignees": public_assignees,
            "leases": [
                {
                    "lease_id": lease["lease_id"],
                    "language": "da",
                    "worker": "worker-id",
                    "contributor": "worker-login",
                    "expires_at": lease["expires_at"],
                    "ownership_mode": "public",
                }
            ],
        },
    )
    if concurrent:
        marker["leases"].append(
            {
                "lease_id": other["lease_id"],
                "language": "sv",
                "worker": "worker-id",
                "contributor": "worker-login",
                "expires_at": other["expires_at"],
                "ownership_mode": "public",
            }
        )
        marker = sign_volunteer_marker(issue_number=741, marker=marker)
    expected_assignees = (
        ["worker-login", "manual-user"] if concurrent else ["manual-user"]
    )
    issue: GithubIssue = {
        "number": 741,
        "title": "[MODEL EVALUATION REQUEST] org/model",
        "body": replace_volunteer_marker(body="- [X] Danish", marker=marker),
        "state": "open",
        "labels": [],
        "assignees": [{"login": "worker-login"}, {"login": "manual-user"}],
    }

    failed_reads = 3 if reason == "unsafe_model" else 0
    removal_failures = 1 if deletion != "applied" else 0

    def provider(request: httpx.Request) -> httpx.Response:
        """Model GitHub reads and apply actual issue/assignment mutations.

        Args:
            request: Outbound GitHub HTTP operation.

        Returns:
            The resulting GitHub response.

        Raises:
            AssertionError: If an unexpected operation is attempted.
            httpx.ConnectError: For the first three issue reads.
            httpx.ReadError: If an applied deletion loses its response.
        """
        nonlocal failed_reads, removal_failures
        path = request.url.path
        if path.endswith("/issues/741") and request.method == "GET" and failed_reads:
            failed_reads -= 1
            raise httpx.ConnectError("temporary GitHub failure", request=request)
        if path.endswith("/assignees") and request.method == "DELETE":
            fail = removal_failures > 0
            removal_failures = max(0, removal_failures - 1)
            if fail and deletion == "silent_noop":
                return httpx.Response(200, json=issue)
            payload = json.loads(request.content)
            issue["assignees"] = [
                item
                for item in issue["assignees"]
                if item["login"] not in payload["assignees"]
            ]
            if fail and deletion == "lost_response":
                raise httpx.ReadError(
                    "assignment deletion response lost", request=request
                )
            return httpx.Response(200, json=issue)
        if path.endswith("/issues/741"):
            if request.method == "PATCH":
                payload = json.loads(request.content)
                issue["body"] = payload["body"]
            assert request.method in {"GET", "PATCH"}
            return httpx.Response(200, json=issue)
        raise AssertionError(f"Unexpected GitHub operation: {request.method} {path}")

    outbound = httpx.AsyncClient(transport=httpx.MockTransport(provider))
    app = create_app(http_client=outbound)
    app.state.redis = native_redis_client
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://testserver",
    ) as client:
        release_request = {
            "protocol_version": PROTOCOL_VERSION,
            "lease_id": lease["lease_id"],
            "reason": reason,
        }
        response = await client.post(
            "/api/worker/release",
            headers={"Authorization": f"Bearer {credential}"},
            json=release_request,
        )
        if reason == "unsafe_model":
            assert response.status_code >= 500, response.text
            assert await worker_declined(
                redis=native_redis_client,
                worker=lease["worker"],
                model_id="org/model",
                revision="a" * 40,
            )
        if reason == "unsafe_model" or deletion != "applied":
            if deletion != "applied":
                assert response.status_code >= 500, response.text
            response = await client.post(
                "/api/worker/release",
                headers={"Authorization": f"Bearer {alternate_credential}"},
                json=release_request,
            )
        assert response.status_code == 200, response.text
        assert [item["login"] for item in issue["assignees"]] == expected_assignees
        signed = parse_volunteer_marker(body=issue["body"])
        assert signed is not None
        assert verify_volunteer_marker(issue_number=741, marker=signed)
        assert ("worker-login" in signed.get("public_assignees", [])) == concurrent
        assert [item["lease_id"] for item in signed["leases"]] == (
            [other["lease_id"]] if concurrent else []
        )
        if concurrent:
            retained = await get_lease_by_id(
                redis=native_redis_client, lease_id=other["lease_id"]
            )
            assert retained is not None and not retained.get("released", False)
        released = await get_lease_by_id(
            redis=native_redis_client, lease_id=lease["lease_id"]
        )
        assert released is not None and released.get("released") is True
        if reason == "user_cancelled":
            repeated = await client.post(
                "/api/worker/release",
                headers={"Authorization": f"Bearer {credential}"},
                json=release_request,
            )
            assert repeated.status_code == 200, repeated.text
            assert [item["login"] for item in issue["assignees"]] == expected_assignees
            released_again = await get_lease_by_id(
                redis=native_redis_client, lease_id=lease["lease_id"]
            )
            assert released_again is not None and released_again.get("released") is True
        heartbeat = await client.post(
            "/api/worker/heartbeat",
            headers={"Authorization": f"Bearer {credential}"},
            json={"protocol_version": PROTOCOL_VERSION, "lease_id": lease["lease_id"]},
        )
        assert heartbeat.status_code == 409
    await outbound.aclose()
