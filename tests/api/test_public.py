"""Public issue and contributor endpoints backed by mocked GitHub."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from fastapi import FastAPI
from redis.asyncio import Redis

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
    native_redis_client: Redis,
    monkeypatch: pytest.MonkeyPatch,
    assignees: list[dict[str, str]],
    avatar: str,
) -> None:
    """Return queue data while excluding spoofed contributor submissions.

    Args:
        native_redis_client:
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
    application.state.redis = native_redis_client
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
    stage: str, monkeypatch: pytest.MonkeyPatch, native_redis_client: Redis
) -> None:
    """Propagate cancellation during queue reads and best-effort classification.

    Args:
        stage: Provider operation to cancel.
        monkeypatch: Isolated bot credential.
        native_redis_client: Disposable Redis SDK.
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
        app.state.redis = native_redis_client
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
    native_redis_client: Redis,
) -> None:
    """Keep safetensors repositories visible while excluding GGUF-only models.

    Args:
        metadata:
            Public Hub model metadata.
        expected:
            Required persistent queue classification.
        monkeypatch:
            Isolated bot credential.
        native_redis_client:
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
        app.state.redis = native_redis_client
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.get("/api/issues")
    assert response.status_code == 200, response.text
    assert {item["name"] for item in response.json()[0]["labels"]} == {expected}


@pytest.mark.anyio
@pytest.mark.parametrize("redis_url", [None, "redis://user:secret@127.0.0.1:1/0"])
async def test_submission_fails_closed_without_exposing_redis_configuration(
    redis_url: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Return a sanitised service failure when Redis is missing or unreachable.

    Args:
        redis_url: Optional unreachable URL including credentials.
        monkeypatch: Isolated runtime configuration.
    """
    monkeypatch.setenv("GITHUB_TOKEN", "test-bot")
    if redis_url is None:
        monkeypatch.delenv("REDIS_URL", raising=False)
    else:
        monkeypatch.setenv("REDIS_URL", redis_url)
    provider_calls = 0

    async def provider(request: httpx.Request) -> httpx.Response:
        """Record any provider work attempted before Redis admission.

        Args:
            request: Unexpected outbound provider request.

        Returns:
            A valid failure response for the provider contract.
        """
        nonlocal provider_calls
        provider_calls += 1
        return httpx.Response(503)

    async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as outbound:
        app = create_app(http_client=outbound, evaluated_models={})
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            response = await client.post(
                "/api/submit-evaluation",
                json={"model_id": "org/model", "language_groups": ["Greek"]},
            )
        if app.state.redis is not None:
            await app.state.redis.aclose()

    assert response.status_code == 503
    assert response.json() == {"error": "Redis is unavailable."}
    assert "secret" not in response.text
    assert "127.0.0.1" not in response.text
    assert provider_calls == 0


@pytest.mark.anyio
async def test_submission_limit_is_atomic_and_isolated_by_peer(
    monkeypatch: pytest.MonkeyPatch, native_redis_client: Redis
) -> None:
    """Admit sixty submissions per peer and block the next before issue creation.

    Args:
        monkeypatch: Isolated GitHub bot credential.
        native_redis_client: Native client connected to the isolated Redis server.
    """
    monkeypatch.setenv("GITHUB_TOKEN", "test-bot")
    created: list[str] = []

    async def provider(request: httpx.Request) -> httpx.Response:
        """Serve public model metadata and accept issue creation.

        Args:
            request: Outbound Hub or GitHub request.

        Returns:
            Provider response matching the requested public operation.
        """
        if request.url.host == "huggingface.co":
            return httpx.Response(200, json={"private": False})
        if request.method == "GET":
            return httpx.Response(200, json={"items": []})
        created.append(request.url.path)
        number = len(created)
        return httpx.Response(
            201,
            json={
                "html_url": f"https://github.com/EuroEval/EuroEval/issues/{number}",
                "number": number,
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as outbound:
        app = create_app(http_client=outbound, evaluated_models={})
        app.state.redis = native_redis_client
        payload = {"model_id": "org/model", "language_groups": ["Greek"]}
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, client=("192.0.2.10", 1234)),
            base_url="http://test",
        ) as client:
            responses = await asyncio.gather(
                *(
                    client.post("/api/submit-evaluation", json=payload)
                    for _ in range(61)
                )
            )
            rejected = next(
                response for response in responses if response.status_code == 429
            )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, client=("192.0.2.11", 1234)),
            base_url="http://test",
        ) as other_peer:
            isolated = await other_peer.post("/api/submit-evaluation", json=payload)

    assert sum(response.status_code == 200 for response in responses) == 60
    assert rejected.status_code == 429
    assert int(rejected.headers["retry-after"]) > 0
    assert isolated.status_code == 200
    assert len(created) == 61


@pytest.mark.anyio
async def test_submission_uses_deployed_weighted_window_counters(
    monkeypatch: pytest.MonkeyPatch, native_redis_client: Redis
) -> None:
    """Honor deployed counters and expire new hourly buckets after two hours.

    Args:
        monkeypatch: Fixed clock and isolated GitHub bot credential.
        native_redis_client: Native client connected to the isolated Redis server.
    """
    monkeypatch.setenv("GITHUB_TOKEN", "test-bot")
    bucket = 500
    now = bucket * 3600 + 1800
    monkeypatch.setattr("euroeval_api.submit_evaluation.time.time", lambda: now)
    previous_key = f"euroeval:submit:198.51.100.3:{bucket - 1}"
    current_key = f"euroeval:submit:198.51.100.3:{bucket}"
    await native_redis_client.set(previous_key, "119", ex=7201)
    created = 0

    async def provider(request: httpx.Request) -> httpx.Response:
        """Serve the model and create the single admitted issue.

        Args:
            request: Outbound Hub or GitHub request.

        Returns:
            Provider response for this public submission workflow.
        """
        nonlocal created
        if request.url.host == "huggingface.co":
            return httpx.Response(200, json={"private": False})
        if request.method == "GET":
            return httpx.Response(200, json={"items": []})
        created += 1
        return httpx.Response(
            201,
            json={
                "html_url": "https://github.com/EuroEval/EuroEval/issues/1",
                "number": 1,
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as outbound:
        app = create_app(http_client=outbound, evaluated_models={})
        app.state.redis = native_redis_client
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, client=("198.51.100.3", 1234)),
            base_url="http://test",
        ) as client:
            payload = {"model_id": "org/model", "language_groups": ["Greek"]}
            first = await client.post("/api/submit-evaluation", json=payload)
            second = await client.post("/api/submit-evaluation", json=payload)

    assert first.status_code == 200
    assert second.status_code == 429
    assert created == 1
    assert await native_redis_client.get(current_key) == "1"
    assert 0 < await native_redis_client.ttl(current_key) <= 7201
