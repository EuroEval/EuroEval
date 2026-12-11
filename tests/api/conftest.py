"""Isolated native Redis fixtures for the API's public workflows."""

from __future__ import annotations

import base64
import hashlib
import json
import subprocess
import tempfile
import threading
import time
import typing as t
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest
import redis
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from redis.asyncio import Redis
from redis.backoff import NoBackoff
from redis.retry import Retry

from euroeval_api.grants import UserGrants


@pytest.fixture
def anyio_backend() -> str:
    """Select the asyncio backend used by the native client.

    Returns:
        Backend name.
    """
    return "asyncio"


class AppGrantProvider:
    """Model GitHub grant checks without bypassing encrypted authority storage."""

    def __init__(self) -> None:
        """Initialise synthetic token ownership and revocation state."""
        self.users: dict[str, str] = {}
        self.revoked: set[str] = set()
        self.permissions = {"issues": "write", "metadata": "read"}
        self.user_status = 200

    def __call__(self, request: httpx.Request) -> httpx.Response:
        """Serve installation and user-authority operations.

        Args:
            request: Outbound GitHub request.

        Returns:
            Response matching the exercised GitHub contract.

        Raises:
            AssertionError: If an unrelated provider operation reaches this adapter.
        """
        path = request.url.path
        payload = json.loads(request.content) if request.content else {}
        authorization = request.headers.get("authorization", "")
        if path == "/app/installations/2" and request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "id": 2,
                    "account": {"login": "EuroEval"},
                    "repository_selection": "selected",
                    "permissions": self.permissions,
                },
            )
        if path == "/app/installations/2/access_tokens" and request.method == "POST":
            assert payload == {"permissions": {"issues": "write", "metadata": "read"}}
            return httpx.Response(
                201, json={"token": "temporary", "permissions": self.permissions}
            )
        if path == "/installation/repositories" and request.method == "GET":
            assert authorization == "Bearer temporary"
            return httpx.Response(
                200,
                json={
                    "repositories": [
                        {"id": 386992479, "full_name": "EuroEval/EuroEval"}
                    ]
                },
            )
        if path == "/installation/token" and request.method == "DELETE":
            assert authorization == "Bearer temporary"
            return httpx.Response(204)
        if path == "/user" and request.method == "GET":
            access = authorization.removeprefix("Bearer ")
            if access in self.revoked or access not in self.users:
                return httpx.Response(401, json={"message": "Bad credentials"})
            if self.user_status != 200:
                return httpx.Response(
                    self.user_status, json={"message": "Provider unavailable"}
                )
            return httpx.Response(200, json={"id": 42, "login": self.users[access]})
        if path == "/applications/test-client/token" and request.method == "POST":
            access = payload.get("access_token")
            if access in self.revoked or access not in self.users:
                return httpx.Response(404, json={"message": "Not Found"})
            return httpx.Response(
                200,
                json={
                    "token": access,
                    "app": {"id": 1, "client_id": "test-client"},
                    "user": {"id": 42, "login": self.users[access]},
                },
            )
        raise AssertionError(f"Unexpected grant operation: {request.method} {path}")

    async def retain(self, redis: Redis, credential: str, contributor: str) -> None:
        """Issue retained encrypted authority through its public interface.

        Args:
            redis: Isolated native Redis client.
            credential: Synthetic broker credential.
            contributor: Verified user owning the credential.
        """
        access = f"access-{credential}"
        self.users[access] = contributor
        await redis.set(
            name="euroeval:worker:credential:"
            + hashlib.sha256(credential.encode()).hexdigest(),
            value=json.dumps({"contributor": contributor, "grant_mode": "app"}),
        )
        async with httpx.AsyncClient(transport=httpx.MockTransport(self)) as http:
            await UserGrants(http=http, redis=redis).retain_user_grant(
                access_token=access,
                refresh_token=f"refresh-{credential}",
                access_expires=int(time.time() * 1000) + 3600000,
                refresh_expires=int(time.time() * 1000) + 86400000,
                credential=credential,
                expected_login=contributor,
            )


@pytest.fixture
def app_grant_provider(valid_app_configuration: rsa.RSAPrivateKey) -> AppGrantProvider:
    """Provide valid synthetic App authority for public workflow tests.

    Args:
        valid_app_configuration: Complete isolated App configuration.

    Returns:
        Stateful provider for installation and user-token checks.
    """
    return AppGrantProvider()


@pytest.fixture
async def native_redis_client(redis_socket_path: Path) -> t.AsyncIterator[Redis]:
    """Connect the native async client directly to the isolated Redis server.

    Args:
        redis_socket_path:
            Socket owned by the isolated server fixture.

    Yields:
        Native async Redis client with decoded string responses.
    """
    client = Redis(
        unix_socket_path=str(redis_socket_path),
        decode_responses=True,
        socket_connect_timeout=2,
        socket_timeout=2,
        retry=Retry(backoff=NoBackoff(), retries=0),
    )
    try:
        yield client
    finally:
        await client.aclose()


@pytest.fixture
def redis_client(redis_socket_path: Path) -> t.Iterator[redis.Redis]:
    """Connect the synchronous client to the isolated Redis server.

    Args:
        redis_socket_path:
            Socket owned by the isolated server fixture.

    Yields:
        Synchronous client connected to the isolated server.
    """
    client = redis.Redis(unix_socket_path=str(redis_socket_path), decode_responses=True)
    try:
        yield client
    finally:
        client.close()


@pytest.fixture
def redis_rest_url(redis_client: redis.Redis) -> t.Iterator[str]:
    """Expose isolated Redis over REST only for archived JS interop coverage.

    Args:
        redis_client: Synchronous client connected to the isolated server.

    Yields:
        Local REST endpoint consumed by the archived coordinator fixture.
    """

    class Handler(BaseHTTPRequestHandler):
        """Translate REST command arrays into Redis operations."""

        def do_POST(self) -> None:
            """Execute a command against the real isolated Redis server."""
            command = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            try:
                result = redis_client.execute_command(*command)
                if isinstance(result, set):
                    result = list(result)
                elif command[0].upper() == "SET" and result is True:
                    result = "OK"
                elif isinstance(result, bool):
                    result = int(result)
                payload = {"result": result}
            except redis.ResponseError as error:
                payload = {"error": str(error)}
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            """Suppress local fixture access logging."""

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.fixture
def redis_socket_path() -> t.Iterator[Path]:
    """Run Redis on a short Unix socket for isolated workflow tests.

    Yields:
        Socket path shared by synchronous and asynchronous clients.

    Raises:
        RuntimeError:
            If Redis exits or cannot become ready.
    """
    with tempfile.TemporaryDirectory(prefix="ee-redis-", dir="/tmp") as directory:
        socket_path = Path(directory) / "redis.sock"
        process = subprocess.Popen(
            [
                "redis-server",
                "--port",
                "0",
                "--unixsocket",
                str(socket_path),
                "--unixsocketperm",
                "700",
                "--save",
                "",
                "--appendonly",
                "no",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        client = redis.Redis(unix_socket_path=str(socket_path), decode_responses=True)
        try:
            for _ in range(100):
                if process.poll() is not None:
                    raise RuntimeError("Redis exited before creating its test socket")
                if socket_path.exists():
                    client.ping()
                    break
                threading.Event().wait(0.02)
            else:
                raise RuntimeError("Redis test socket did not become ready")
            yield socket_path
        finally:
            client.close()
            process.terminate()
            process.wait(timeout=5)


@pytest.fixture
def valid_app_configuration(monkeypatch: pytest.MonkeyPatch) -> rsa.RSAPrivateKey:
    """Install a complete synthetic GitHub App configuration for HTTP workflows.

    Args:
        monkeypatch:
            Isolated process environment updates.

    Returns:
        RSA private key used by the synthetic provider adapter.
    """
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    values = {
        "VOLUNTEER_GITHUB_APP_CLIENT_ID": "test-client",
        "VOLUNTEER_GITHUB_APP_CLIENT_SECRET": "test-secret",
        "VOLUNTEER_GITHUB_APP_ID": "1",
        "VOLUNTEER_GITHUB_APP_PRIVATE_KEY": key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        ).decode(),
        "VOLUNTEER_GITHUB_APP_INSTALLATION_ID": "2",
        "VOLUNTEER_GITHUB_APP_REPOSITORY_ID": "386992479",
        "VOLUNTEER_GITHUB_APP_TOKEN_ENCRYPTION_KEY": base64.b64encode(
            bytes(range(32))
        ).decode(),
    }
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    return key
