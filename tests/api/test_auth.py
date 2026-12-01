"""Public HTTP checks for mandatory GitHub App authentication."""

from __future__ import annotations

import base64
import hashlib
import json
import time

import httpx
import pytest
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from redis.asyncio import Redis

from euroeval_api.app import create_app
from euroeval_api.dependencies import PROTOCOL_VERSION

_APP_SETTINGS = (
    "VOLUNTEER_GITHUB_APP_CLIENT_ID",
    "VOLUNTEER_GITHUB_APP_CLIENT_SECRET",
    "VOLUNTEER_GITHUB_APP_ID",
    "VOLUNTEER_GITHUB_APP_PRIVATE_KEY",
    "VOLUNTEER_GITHUB_APP_INSTALLATION_ID",
    "VOLUNTEER_GITHUB_APP_REPOSITORY_ID",
    "VOLUNTEER_GITHUB_APP_TOKEN_ENCRYPTION_KEY",
)


@pytest.mark.anyio
async def test_app_device_flow_pending_slowdown_replay_reuse_and_revoke(
    native_redis_client: Redis, valid_app_configuration: rsa.RSAPrivateKey
) -> None:
    """Exercise the complete public App device-flow lifecycle over HTTP."""
    poll_results = iter(("authorization_pending", "slow_down", "authorised"))
    exchanges: list[str] = []
    permissions = {"issues": "write", "metadata": "read"}

    def provider(request: httpx.Request) -> httpx.Response:
        path, method = request.url.path, request.method
        authorization = request.headers.get("authorization", "")
        payload = json.loads(request.content or b"{}")
        if path == "/app/installations/2" and method == "GET":
            header, claims, signature = authorization.removeprefix("Bearer ").split(".")
            try:
                valid_app_configuration.public_key().verify(
                    base64.urlsafe_b64decode(signature + "=" * (-len(signature) % 4)),
                    f"{header}.{claims}".encode(),
                    padding.PKCS1v15(),
                    hashes.SHA256(),
                )
            except InvalidSignature:
                return httpx.Response(401)
            decoded = json.loads(
                base64.urlsafe_b64decode(claims + "=" * (-len(claims) % 4))
            )
            if decoded.get("iss") != "1" or decoded["exp"] - time.time() > 600:
                return httpx.Response(401)
            return httpx.Response(
                200,
                json={
                    "id": 2,
                    "account": {"login": "EuroEval"},
                    "repository_selection": "selected",
                    "permissions": permissions,
                },
            )
        if (
            path == "/app/installations/2/access_tokens"
            and method == "POST"
            and payload == {"permissions": permissions}
        ):
            return httpx.Response(
                201, json={"token": "temporary.token", "permissions": permissions}
            )
        if (
            path == "/installation/repositories"
            and authorization == "Bearer temporary.token"
        ):
            return httpx.Response(
                200,
                json={
                    "repositories": [
                        {"id": 386992479, "full_name": "EuroEval/EuroEval"}
                    ]
                },
            )
        if (
            path == "/installation/token"
            and method == "DELETE"
            and authorization == "Bearer temporary.token"
        ):
            return httpx.Response(204)
        if (
            path == "/login/device/code"
            and method == "POST"
            and payload == {"client_id": "test-client", "scope": "offline_access"}
        ):
            return httpx.Response(
                200,
                json={
                    "device_code": "device.secret",
                    "user_code": "ABCD-EFGH",
                    "verification_uri": "https://github.com/login/device",
                    "expires_in": 600,
                    "interval": 5,
                },
            )
        if path == "/login/oauth/access_token":
            if payload.get("client_id") != "test-client":
                return httpx.Response(401)
            if payload.get("device_code") != "device.secret":
                return httpx.Response(401)
            outcome = next(poll_results)
            exchanges.append(outcome)
            if outcome != "authorised":
                return httpx.Response(200, json={"error": outcome})
            return httpx.Response(
                200,
                json={
                    "access_token": "access.token",
                    "refresh_token": "refresh.token",
                    "expires_in": 3600,
                    "refresh_token_expires_in": 86400,
                },
            )
        if path == "/user" and authorization == "Bearer access.token":
            return httpx.Response(200, json={"id": 4, "login": "volunteer"})
        if (
            path == "/repos/EuroEval/EuroEval"
            and authorization == "Bearer access.token"
        ):
            return httpx.Response(
                200, json={"id": 386992479, "full_name": "EuroEval/EuroEval"}
            )
        if path == "/applications/test-client/token":
            if (
                method == "POST"
                and authorization == "Basic dGVzdC1jbGllbnQ6dGVzdC1zZWNyZXQ="
            ):
                return httpx.Response(
                    200,
                    json={
                        "token": "access.token",
                        "app": {"client_id": "test-client", "id": 1},
                        "user": {"id": 4, "login": "volunteer"},
                    },
                )
            if (
                method == "DELETE"
                and authorization == "Basic dGVzdC1jbGllbnQ6dGVzdC1zZWNyZXQ="
                and payload == {"access_token": "access.token"}
            ):
                return httpx.Response(204)
        return httpx.Response(500)

    async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as outbound:
        application = create_app(http_client=outbound, evaluated_models={})
        application.state.redis = native_redis_client
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=application), base_url="http://testserver"
        ) as client:
            started = await client.post(
                "/api/worker/auth/start", json={"protocol_version": PROTOCOL_VERSION}
            )
            assert started.status_code == 200
            session = started.json()["session_id"]
            poll_body = {"protocol_version": PROTOCOL_VERSION, "session_id": session}
            pending = await client.post("/api/worker/auth/poll", json=poll_body)
            assert pending.status_code == 202
            assert pending.json()["retry_after"] == 5
            session_key = f"euroeval:worker:device:{session}"
            stored_json = await native_redis_client.get(session_key)
            assert isinstance(stored_json, str)
            stored = json.loads(stored_json)
            stored["next_poll_at"] = 0
            await native_redis_client.set(session_key, json.dumps(stored), ex=900)
            slowed = await client.post("/api/worker/auth/poll", json=poll_body)
            assert slowed.status_code == 202
            assert slowed.json()["retry_after"] == 10
            stored_json = await native_redis_client.get(session_key)
            assert isinstance(stored_json, str)
            stored = json.loads(stored_json)
            stored["next_poll_at"] = 0
            await native_redis_client.set(session_key, json.dumps(stored), ex=900)
            authorised = await client.post("/api/worker/auth/poll", json=poll_body)
            assert authorised.status_code == 200
            credential = authorised.json()["credential"]
            replay = await client.post("/api/worker/auth/poll", json=poll_body)
            assert replay.status_code == 400
            reused = await client.post(
                "/api/worker/claim",
                headers={"Authorization": f"Bearer {credential}"},
                json={"protocol_version": PROTOCOL_VERSION},
            )
            assert reused.status_code != 401
            revoked = await client.post(
                "/api/worker/auth/revoke",
                headers={"Authorization": f"Bearer {credential}"},
            )
            assert revoked.status_code == 200

    assert exchanges == ["authorization_pending", "slow_down", "authorised"]


@pytest.mark.anyio
@pytest.mark.parametrize("device_code", [None, "", 42])
async def test_auth_poll_consumes_malformed_app_session_before_provider_exchange(
    native_redis_client: Redis, valid_app_configuration: None, device_code: object
) -> None:
    """Reject malformed stored device codes without contacting GitHub."""
    session_id = "valid-session-identifier"
    session = {
        "app_mode": True,
        "repository_id": 386992479,
        "client_id": "test-client",
        "device_code": device_code,
    }
    await native_redis_client.set(
        name=f"euroeval:worker:device:{session_id}", value=json.dumps(session)
    )
    requests: list[httpx.Request] = []

    def provider(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(500)

    async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as outbound:
        application = create_app(http_client=outbound, evaluated_models={})
        application.state.redis = native_redis_client
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=application), base_url="http://testserver"
        ) as client:
            response = await client.post(
                "/api/worker/auth/poll",
                json={"protocol_version": PROTOCOL_VERSION, "session_id": session_id},
            )

    assert response.status_code == 400
    assert requests == []
    assert await native_redis_client.get(f"euroeval:worker:device:{session_id}") is None


@pytest.mark.anyio
async def test_auth_start_fails_closed_without_app_configuration(
    monkeypatch: pytest.MonkeyPatch, native_redis_client: Redis
) -> None:
    """Legacy OAuth credentials cannot enable device onboarding.

    Args:
        monkeypatch: Isolated process environment updates.
        native_redis_client: Official async Native client connected to real local Redis.
    """
    for name in _APP_SETTINGS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GITHUB_OAUTH_CLIENT_ID", "unused-client")
    monkeypatch.setenv("GITHUB_OAUTH_CLIENT_SECRET", "unused-secret")
    requests: list[httpx.Request] = []

    def provider(request: httpx.Request) -> httpx.Response:
        """Capture any provider request and reject it.

        Args:
            request: Outbound provider request.

        Returns:
            An unexpected-request response.
        """
        requests.append(request)
        return httpx.Response(500)

    async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as outbound:
        application = create_app(http_client=outbound, evaluated_models={})
        application.state.redis = native_redis_client
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=application), base_url="http://testserver"
        ) as client:
            response = await client.post(
                "/api/worker/auth/start", json={"protocol_version": PROTOCOL_VERSION}
            )

    assert response.status_code == 503
    assert requests == []


@pytest.mark.anyio
async def test_invalid_app_private_key_blocks_worker_before_provider_activity(
    native_redis_client: Redis,
    valid_app_configuration: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject malformed local App configuration before worker route activity."""
    monkeypatch.setenv("VOLUNTEER_GITHUB_APP_PRIVATE_KEY", "not-a-private-key")
    credential = "app-worker-credential"
    digest = hashlib.sha256(credential.encode()).hexdigest()
    await native_redis_client.set(
        name=f"euroeval:worker:credential:{digest}",
        value=json.dumps({"contributor": "worker", "grant_mode": "app"}),
    )
    requests: list[httpx.Request] = []

    def provider(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(500)

    async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as outbound:
        application = create_app(http_client=outbound, evaluated_models={})
        application.state.redis = native_redis_client
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=application), base_url="http://testserver"
        ) as client:
            response = await client.post(
                "/api/worker/claim",
                headers={"Authorization": f"Bearer {credential}"},
                json={"protocol_version": PROTOCOL_VERSION},
            )

    assert response.status_code == 503
    assert requests == []


@pytest.mark.anyio
async def test_legacy_credential_is_blocked_but_remains_locally_revocable(
    native_redis_client: Redis, valid_app_configuration: None
) -> None:
    """Keep old worker credentials out of ordinary routes but allow local revoke."""
    credential = "legacy-worker-credential"
    digest = hashlib.sha256(credential.encode()).hexdigest()
    await native_redis_client.set(
        name=f"euroeval:worker:credential:{digest}",
        value=json.dumps({"contributor": "legacy-user"}),
    )

    async def provider(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as outbound:
        application = create_app(http_client=outbound, evaluated_models={})
        application.state.redis = native_redis_client
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=application), base_url="http://testserver"
        ) as client:
            headers = {"Authorization": f"Bearer {credential}"}
            ordinary = await client.post(
                "/api/worker/claim",
                headers=headers,
                json={"protocol_version": PROTOCOL_VERSION},
            )
            revoked = await client.post("/api/worker/auth/revoke", headers=headers)

    assert ordinary.status_code == 401
    assert revoked.status_code == 200
    assert await native_redis_client.get(f"euroeval:worker:credential:{digest}") is None
