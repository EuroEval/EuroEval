"""Shared request and client dependencies for the native API."""

import asyncio
import json
import os
import typing as t
from pathlib import Path

import httpx
from fastapi import HTTPException, Request
from pydantic_core import from_json
from redis.asyncio import Redis
from redis.backoff import NoBackoff
from redis.retry import Retry
from starlette.requests import ClientDisconnect

from euroeval_worker import PROTOCOL_VERSION


async def fetch_with_retry(
    http: httpx.AsyncClient,
    url: str,
    method: str = "GET",
    *,
    headers: dict[str, str] | None = None,
    body: object | None = None,
) -> httpx.Response:
    """Replay safe reads, but never repeat an ambiguous credential or issue write.

    Args:
        http:
            Shared outbound connection pool.
        url:
            Provider endpoint.
        method (optional):
            HTTP method, defaulting to GET.
        headers (optional):
            Provider headers, defaulting to none.
        body (optional):
            JSON body, defaulting to none.

    Returns:
        Final provider response.

    Raises:
        httpx.TransportError:
            If the final safe request attempt fails at the transport.
    """
    method = method.upper()
    if method not in {"GET", "HEAD", "OPTIONS"}:
        return await http.request(
            method=method, url=url, headers=headers, json=body, follow_redirects=True
        )
    response = None
    for attempt in range(3):
        try:
            response = await http.request(
                method=method,
                url=url,
                headers=headers,
                json=body,
                follow_redirects=True,
            )
        except httpx.TransportError:
            if attempt == 2:
                raise
            await asyncio.sleep(0.1 * (attempt + 1))
            continue
        if (
            response.status_code not in {408, 425, 429, 500, 502, 503, 504}
            or attempt == 2
        ):
            return response
        retry_after = response.headers.get("retry-after", "")
        seconds = (
            min(30, float(retry_after))
            if retry_after.isascii() and retry_after.isdecimal()
            else 0
        )
        await asyncio.sleep(max(0.1 * (attempt + 1), seconds))
    return t.cast(httpx.Response, response)


def get_evaluated_models(request: Request) -> dict[str, list[str]]:
    """Load and validate the packaged index before any issue-creation decision.

    Args:
        request: Incoming request.

    Returns:
        Model IDs mapped to their evaluated language groups.

    Raises:
        HTTPException: If the index is missing or malformed.
    """
    index = request.app.state.evaluated_models
    try:
        if index is None:
            index = json.loads(Path("dist/evaluated-models.json").read_text())
    except (OSError, ValueError) as error:
        raise HTTPException(
            status_code=503, detail="Evaluated model index unavailable"
        ) from error
    if not isinstance(index, dict) or any(
        not isinstance(key, str)
        or not isinstance(groups, list)
        or any(not isinstance(group, str) for group in groups)
        for key, groups in index.items()
    ):
        raise HTTPException(status_code=503, detail="Evaluated model index unavailable")
    request.app.state.evaluated_models = index
    return t.cast(dict[str, list[str]], index)


def get_http(request: Request) -> httpx.AsyncClient:
    """Return the application's outbound connection pool.

    Args:
        request: Incoming request.

    Returns:
        Shared HTTP client.

    Raises:
        HTTPException: If application startup has not completed.
    """
    client = request.app.state.http
    if client is None:
        raise HTTPException(status_code=503, detail="HTTP client unavailable")
    return client


async def get_redis(request: Request) -> Redis:
    """Return the shared Redis client without requiring Redis for public assets.

    Args:
        request: Incoming request.

    Returns:
        Native asynchronous Redis client.

    Raises:
        HTTPException: If Redis configuration is missing or invalid.
    """
    if request.app.state.redis is None:
        url = os.environ.get("REDIS_URL")
        if not url:
            raise HTTPException(status_code=503, detail="Redis is unavailable.")
        try:
            request.app.state.redis = Redis.from_url(
                url,
                decode_responses=True,
                socket_connect_timeout=2,
                socket_timeout=2,
                retry_on_timeout=False,
                retry=Retry(backoff=NoBackoff(), retries=0),
            )
        except (ValueError, TypeError):
            raise HTTPException(
                status_code=503, detail="Redis is unavailable."
            ) from None
    return request.app.state.redis


async def read_json(request: Request, limit: int = 8192) -> dict[str, object]:
    """Read a bounded JSON object using the existing protocol's strict syntax.

    Args:
        request: Incoming request.
        limit (optional): Maximum UTF-8 body size in bytes.

    Returns:
        Parsed request object.

    Raises:
        HTTPException: If the request is disconnected, oversized, or invalid.
    """
    try:
        body = await request.body()
        if len(body) > limit:
            raise HTTPException(status_code=413, detail="Request body is too large.")
        parsed = from_json(body, allow_inf_nan=False)
    except (ValueError, ClientDisconnect) as error:
        raise HTTPException(status_code=400, detail="Invalid JSON") from error
    if not isinstance(parsed, dict):
        raise HTTPException(
            status_code=400, detail="Request body must be a JSON object."
        )
    return t.cast(dict[str, object], parsed)


def require_env(name: str) -> str:
    """Read required configuration without loading credential files.

    Args:
        name: Environment variable name.

    Returns:
        Configured non-empty value.

    Raises:
        HTTPException: If configuration is absent.
    """
    value = os.getenv(name)
    if not value:
        raise HTTPException(status_code=503, detail=f"Deployment is missing {name}.")
    return value


def require_protocol(body: dict[str, object]) -> None:
    """Require the deployed worker protocol rather than accepting numeric versions.

    Args:
        body: Parsed worker request.

    Raises:
        HTTPException: If the protocol is unsupported.
    """
    if body.get("protocol_version") != PROTOCOL_VERSION:
        raise HTTPException(
            status_code=400, detail=f"protocol_version must be {PROTOCOL_VERSION}."
        )
