"""Public HTTP checks for mandatory GitHub App authentication."""

from __future__ import annotations

import httpx
import pytest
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
