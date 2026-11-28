"""Public issue and contributor endpoints backed by mocked GitHub."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from fastapi import FastAPI
from upstash_redis.asyncio import Redis

from euroeval_api.app import create_app
from euroeval_api.markers import sign_volunteer_marker


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("assignees", "avatar"),
    [
        ([], "https://github.com/trusted-user.png?size=64"),
        (
            [
                {"login": "TRUSTED-USER"},
                {"login": "trusted-user", "avatar_url": ""},
                {"login": "Trusted-User", "avatar_url": "first-avatar"},
                {"login": "trusted-user", "avatar_url": "later-avatar"},
            ],
            "first-avatar",
        ),
    ],
)
async def test_public_queue_and_contributor_credits_require_signed_evidence(
    upstash_client: Redis,
    monkeypatch: pytest.MonkeyPatch,
    assignees: list[dict[str, str]],
    avatar: str,
) -> None:
    """Return queue data while excluding spoofed contributor submissions.

    Args:
        upstash_client:
            Disposable Redis SDK.
        monkeypatch:
            Isolated marker signing secret.
        assignees:
            Historical credits and provider avatar metadata.
        avatar:
            Expected avatar for the verified contributor.
    """
    monkeypatch.setenv("VOLUNTEER_MARKER_SECRET", "marker-secret")
    signed = sign_volunteer_marker(
        issue_number=501,
        marker={
            "protocol_version": "volunteer-worker/v1",
            "coordinator": "worker",
            "submission": "submitted",
            "leases": [],
            "submissions": [
                {
                    "submission_id": "valid",
                    "language": "el",
                    "manifest_path": "results/valid.json",
                    "submitted_at": "2026-01-01T00:00:00Z",
                    "verified_contributor": "trusted-user",
                    "result_count": 1,
                    "status": "accepted",
                    "ownership_mode": "public",
                }
            ],
        },
    )
    forged = dict(signed)
    forged["submissions"] = [
        {
            "submission_id": "forged",
            "language": "el",
            "manifest_path": "results/forged.json",
            "submitted_at": "2026-01-01T00:00:00Z",
            "verified_contributor": "spoofed-user",
            "result_count": 1,
            "status": "accepted",
            "ownership_mode": "public",
        }
    ]
    issues: list[dict[str, object]] = [
        {
            "number": 501,
            "title": "[MODEL EVALUATION REQUEST] Valid",
            "body": (
                "- [X] Greek\n"
                f"<!-- euroeval-volunteer-worker:v1 {json.dumps(signed)} -->"
            ),
            "state": "open",
            "labels": [],
            "assignees": assignees,
        },
        {
            "number": 502,
            "title": "[MODEL EVALUATION REQUEST] Forged",
            "body": (
                "- [X] Greek\n"
                f"<!-- euroeval-volunteer-worker:v1 {json.dumps(forged)} -->"
            ),
            "state": "open",
            "labels": [],
        },
    ]

    async def github(request: httpx.Request) -> httpx.Response:
        """Serve queue reads without making network requests.

        Args:
            request:
                Provider request.

        Returns:
            GitHub issue list or rejection for unsupported mutations.
        """
        if request.method == "GET":
            return httpx.Response(200, json=issues)
        return httpx.Response(422, json={"message": "unsupported mutation"})

    outbound = httpx.AsyncClient(transport=httpx.MockTransport(github))
    application: FastAPI = create_app(http_client=outbound, evaluated_models={})
    application.state.redis = upstash_client
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=application), base_url="http://test"
    ) as client:
        queue = await client.get("/api/hall-of-fame", params={"projection": "queue"})
        credits = await client.get("/api/hall-of-fame")
    await outbound.aclose()
    assert queue.status_code == 200
    assert queue.json()[0]["allLanguagesComplete"] is True
    assert credits.status_code == 200
    credit_data = json.dumps(credits.json())
    assert "trusted-user" in credit_data
    assert "spoofed-user" not in credit_data
    trusted_credit = next(
        item for item in credits.json() if item["login"] == "trusted-user"
    )
    assert trusted_credit["count"] == 1
    assert trusted_credit["avatarUrl"] == avatar


@pytest.mark.anyio
@pytest.mark.parametrize("stage", ["queue", "model", "label"])
async def test_queue_cancellation_propagates(
    stage: str, monkeypatch: pytest.MonkeyPatch, upstash_client: Redis
) -> None:
    """Propagate cancellation during queue reads and best-effort classification.

    Args:
        stage: Provider operation to cancel.
        monkeypatch: Isolated bot credential.
        upstash_client: Disposable Redis SDK.
    """
    monkeypatch.setenv("GITHUB_TOKEN", "test-bot")
    issue = {"number": 42, "title": "org/model", "labels": []}

    def provider(request: httpx.Request) -> httpx.Response:
        """Serve provider responses until the selected operation is cancelled.

        Args:
            request: Outbound provider request.

        Returns:
            Queue issues or model metadata.

        Raises:
            CancelledError: When the selected provider operation is reached.
        """
        operation = (
            "model"
            if request.url.host == "huggingface.co"
            else "label"
            if request.method == "POST"
            else "queue"
        )
        if operation == stage:
            raise asyncio.CancelledError
        return httpx.Response(200, json=[issue] if operation == "queue" else {})

    async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as outbound:
        app = create_app(http_client=outbound, evaluated_models={})
        app.state.redis = upstash_client
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            with pytest.raises(asyncio.CancelledError):
                await client.get("/api/issues")


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        (
            {
                "tags": ["GGUF"],
                "siblings": [
                    {"rfilename": "model.gguf"},
                    {"rfilename": "model.safetensors"},
                ],
            },
            "not-gguf",
        ),
        ({"siblings": [{"rfilename": "quant/model.gguf"}]}, "gguf"),
        ({"library_name": "GGUF", "siblings": []}, "gguf"),
    ],
)
async def test_queue_labels_preserve_mixed_format_models(
    metadata: dict[str, object],
    expected: str,
    monkeypatch: pytest.MonkeyPatch,
    upstash_client: Redis,
) -> None:
    """Keep safetensors repositories visible while excluding GGUF-only models.

    Args:
        metadata:
            Public Hub model metadata.
        expected:
            Required persistent queue classification.
        monkeypatch:
            Isolated bot credential.
        upstash_client:
            Disposable Redis SDK.
    """
    monkeypatch.setenv("GITHUB_TOKEN", "test-bot")
    issue = {
        "number": 42,
        "title": "[MODEL EVALUATION REQUEST] org/model",
        "body": "- [X] Greek",
        "labels": [],
        "assignees": [],
    }

    def provider(request: httpx.Request) -> httpx.Response:
        """Serve classification metadata and persist the required label.

        Args:
            request:
                Public provider operation.

        Returns:
            GitHub issue list, label receipt or Hub metadata.

        """
        if request.url.host == "huggingface.co":
            assert request.url.path == "/api/models/org/model"
            return httpx.Response(200, json=metadata)
        if request.method == "POST":
            assert request.url.path.endswith("/issues/42/labels")
            labels = json.loads(request.content)["labels"]
            assert labels == [expected]
            return httpx.Response(200, json=[{"name": name} for name in labels])
        assert request.method == "GET"
        assert request.url.path == "/repos/EuroEval/EuroEval/issues"
        return httpx.Response(200, json=[issue])

    async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as outbound:
        app = create_app(http_client=outbound, evaluated_models={})
        app.state.redis = upstash_client
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.get("/api/issues")
    assert response.status_code == 200, response.text
    assert {item["name"] for item in response.json()[0]["labels"]} == {expected}
