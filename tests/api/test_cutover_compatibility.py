"""Cross-implementation regression coverage for the API cutover."""

from __future__ import annotations

import json
import os
import subprocess
import tarfile
import typing as t
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from redis.asyncio import Redis

from euroeval_api.app import create_app
from euroeval_api.dependencies import PROTOCOL_VERSION

_FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def legacy_broker(tmp_path: Path) -> Path:
    """Unpack the provenance-pinned production coordinator handlers.

    Args:
        tmp_path:
            Isolated extraction directory.

    Returns:
        Root of the legacy handler snapshot.
    """
    with tarfile.open(_FIXTURES / "legacy-coordinator.tar.gz", "r:gz") as archive:
        archive.extractall(path=tmp_path, filter="data")
    return tmp_path


@pytest.mark.anyio
@pytest.mark.parametrize("legacy_acquires", [True, False])
async def test_coordinator_lock_is_shared_across_cutover(
    native_redis_client: Redis,
    redis_rest_url: str,
    monkeypatch: pytest.MonkeyPatch,
    legacy_broker: Path,
    legacy_acquires: bool,
) -> None:
    """Share lock ownership, fencing and reacquisition across both handlers.

    Args:
        native_redis_client:
            Native client connected to disposable Redis.
        redis_rest_url:
            Local REST adapter reserved for the archived JavaScript coordinator.
        monkeypatch:
            Isolated coordinator credentials.
        legacy_broker:
            Authentic production handlers from the pinned snapshot.
        legacy_acquires:
            Which implementation acquires the initial lock.
    """
    secret = "fixture-coordinator-secret"
    monkeypatch.setenv("WORKER_COORDINATOR_SECRET", secret)
    application: FastAPI = create_app(evaluated_models={})
    application.state.redis = native_redis_client
    transport = httpx.ASGITransport(app=application)
    redis_url = redis_rest_url
    runner = _FIXTURES / "legacy-coordinator-runner.mjs"

    async with httpx.AsyncClient(
        transport=transport, base_url="http://native.test"
    ) as client:
        native_headers = {"x-coordinator-secret": secret}

        async def native(path: str, payload: dict[str, object]) -> httpx.Response:
            """Send a public native coordinator request.

            Args:
                path:
                    Coordinator route path.
                payload:
                    Protocol fields.

            Returns:
                Native HTTP response.
            """
            return await client.post(
                path,
                headers=native_headers,
                json={"protocol_version": PROTOCOL_VERSION, **payload},
            )

        def legacy(route: str, payload: dict[str, object]) -> dict[str, object]:
            """Invoke a real legacy route with network restricted to Redis.

            Args:
                route:
                    Snapshot-relative handler path.
                payload:
                    Protocol fields.

            Returns:
                Legacy HTTP status and decoded response body.
            """
            environment = {
                **os.environ,
                "LEGACY_BROKER_ROOT": str(legacy_broker),
                "LEGACY_BROKER_ROUTE": route,
                "UPSTASH_REDIS_REST_URL": redis_url,
                "UPSTASH_REDIS_REST_TOKEN": "fixture-token",
                "WORKER_COORDINATOR_SECRET": secret,
            }
            completed = subprocess.run(
                ["node", str(runner)],
                input=json.dumps(
                    {
                        "headers": {
                            "x-coordinator-secret": secret,
                            "content-type": "application/json",
                        },
                        "body": {"protocol_version": PROTOCOL_VERSION, **payload},
                    }
                ),
                text=True,
                capture_output=True,
                check=True,
                env=environment,
            )
            return t.cast(dict[str, object], json.loads(completed.stdout))

        issue = 987_321 if legacy_acquires else 987_322
        lock_path = "/api/worker/coordinator-lock"
        renew_path = "/api/worker/coordinator-renew"
        release_path = "/api/worker/coordinator-release"
        lock_route = "api/worker/coordinator-lock.js"
        renew_route = "api/worker/coordinator-renew.js"
        release_route = "api/worker/coordinator-release.js"
        if legacy_acquires:
            initial_response = legacy(lock_route, {"issue_number": issue})
            initial_status, initial_body = (
                initial_response["status"],
                initial_response["body"],
            )
        else:
            initial_response = await native(lock_path, {"issue_number": issue})
            initial_status, initial_body = (
                initial_response.status_code,
                initial_response.json(),
            )
        assert initial_status == 200
        token = t.cast(str, t.cast(dict[str, object], initial_body)["token"])
        opposite = (
            await native(lock_path, {"issue_number": issue})
            if legacy_acquires
            else legacy(lock_route, {"issue_number": issue})
        )
        status = (
            opposite.status_code
            if isinstance(opposite, httpx.Response)
            else opposite["status"]
        )
        assert status == 409

        renew = (
            legacy(renew_route, {"issue_number": issue, "token": token})
            if legacy_acquires
            else await native(renew_path, {"issue_number": issue, "token": token})
        )
        renew_status = renew["status"] if isinstance(renew, dict) else renew.status_code
        assert renew_status == 200
        foreign = "not-the-owner"
        wrong_renew = (
            await native(renew_path, {"issue_number": issue, "token": foreign})
            if legacy_acquires
            else legacy(renew_route, {"issue_number": issue, "token": foreign})
        )
        wrong_status = (
            wrong_renew.status_code
            if isinstance(wrong_renew, httpx.Response)
            else wrong_renew["status"]
        )
        assert wrong_status == 409
        wrong_release = (
            await native(release_path, {"issue_number": issue, "token": foreign})
            if legacy_acquires
            else legacy(release_route, {"issue_number": issue, "token": foreign})
        )
        wrong_release_status = (
            wrong_release.status_code
            if isinstance(wrong_release, httpx.Response)
            else wrong_release["status"]
        )
        assert wrong_release_status == 200
        still_held = (
            await native(lock_path, {"issue_number": issue})
            if legacy_acquires
            else legacy(lock_route, {"issue_number": issue})
        )
        still_held_status = (
            still_held.status_code
            if isinstance(still_held, httpx.Response)
            else still_held["status"]
        )
        assert still_held_status == 409

        released = (
            await native(release_path, {"issue_number": issue, "token": token})
            if legacy_acquires
            else legacy(release_route, {"issue_number": issue, "token": token})
        )
        release_status = (
            released.status_code
            if isinstance(released, httpx.Response)
            else released["status"]
        )
        assert release_status == 200
        reacquired = (
            await native(lock_path, {"issue_number": issue})
            if legacy_acquires
            else legacy(lock_route, {"issue_number": issue})
        )
        reacquired_status = (
            reacquired.status_code
            if isinstance(reacquired, httpx.Response)
            else reacquired["status"]
        )
        assert reacquired_status == 200
