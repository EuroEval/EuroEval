"""Standalone native HTTP application for EuroEval."""

from __future__ import annotations

import os
import typing as t
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.routing import APIRoute
from redis.exceptions import RedisError
from starlette.datastructures import Headers, MutableHeaders
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from . import (
    auth,
    claim,
    coordinator,
    corpus,
    finalise,
    hall_of_fame,
    heartbeat,
    issues,
    promotion,
    release,
    release_lease,
    result,
    submit_evaluation,
)
from .dependencies import PROTOCOL_VERSION, get_evaluated_models


class _Transport:
    """Enforce bounded bodies and route-specific CORS without trusting proxy headers."""

    def __init__(self, app: ASGIApp) -> None:
        """Wrap the native application.

        Args:
            app: Native ASGI application.
        """
        self.app = app
        self.origins = {
            origin.strip()
            for origin in os.getenv(
                "API_ALLOWED_ORIGINS", "https://euroeval.com,https://www.euroeval.com"
            ).split(",")
            if origin.strip()
        }

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Apply per-request transport limits and origin handling.

        Args:
            scope: ASGI request metadata.
            receive: Incoming request channel.
            send: Outgoing response channel.
        """
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        origin = headers.get("origin")
        allowed = origin in self.origins

        async def send_headers(message: Message) -> None:
            """Apply CORS and cache metadata to actual HTTP responses.

            Args:
                message: Outgoing ASGI message.
            """
            if message["type"] == "http.response.start":
                outgoing = MutableHeaders(scope=message)
                outgoing.setdefault("cache-control", "no-store")
                vary = outgoing.get("vary", "")
                if "origin" not in {value.strip().lower() for value in vary.split(",")}:
                    outgoing["vary"] = f"{vary}, Origin".strip(", ")
                if "access-control-allow-origin" in outgoing:
                    del outgoing["access-control-allow-origin"]
                if allowed:
                    outgoing["access-control-allow-origin"] = t.cast(str, origin)
            await send(message)

        if scope["method"] == "OPTIONS":
            routes = t.cast(FastAPI, scope["app"]).routes
            methods = {
                method
                for route in routes
                if isinstance(route, APIRoute) and route.path == scope["path"]
                for method in route.methods
            }
            requested = headers.get("access-control-request-method", "")
            supplied = {
                header.strip().lower()
                for header in headers.get("access-control-request-headers", "").split(
                    ","
                )
                if header.strip()
            }
            permitted = {
                "content-type",
                "authorization",
                "x-coordinator-secret",
                "x-promotion-secret",
            }
            status = (
                404
                if not methods
                else 403
                if (origin and not allowed) or supplied - permitted
                else 405
                if requested and requested not in methods
                else 204
            )
            response = Response(
                status_code=status,
                headers={
                    "access-control-allow-methods": ", ".join(
                        sorted(methods | {"OPTIONS"})
                    ),
                    "access-control-allow-headers": ", ".join(sorted(permitted)),
                },
            )
            await response(scope, receive, send_headers)
            return
        declared = headers.get("content-length", "0")
        if declared.isdecimal() and int(declared) > 2 * 1024 * 1024:
            await JSONResponse(
                {"error": "Request body is too large."}, status_code=413
            )(scope, receive, send_headers)
            return
        consumed = 0

        async def bounded_receive() -> Message:
            """Bound streamed bodies even when Content-Length is absent or false.

            Returns:
                Next bounded ASGI request message.

            Raises:
                HTTPException: If the stream exceeds two MiB.
            """
            nonlocal consumed
            message = await receive()
            consumed += len(message.get("body", b""))
            if consumed > 2 * 1024 * 1024:
                raise HTTPException(
                    status_code=413, detail="Request body is too large."
                )
            return message

        await self.app(scope, bounded_receive, send_headers)


async def _evaluated_index(request: Request) -> JSONResponse:
    """Serve the validated index used to prevent duplicate evaluation requests.

    Args:
        request: Incoming request.

    Returns:
        Cacheable generated index, or an unavailable response.
    """
    return JSONResponse(
        get_evaluated_models(request=request),
        headers={"cache-control": "public, max-age=300"},
    )


async def _invalid_request(request: Request, error: Exception) -> JSONResponse:
    """Reject invalid JSON/parameters with the existing API's 400 status.

    Args:
        request: Incoming request.
        error: Native validation failure.

    Returns:
        Public protocol failure.
    """
    return await _http_error(
        request=request, error=HTTPException(status_code=400, detail="Invalid request")
    )


async def _http_error(request: Request, error: Exception) -> JSONResponse:
    """Keep public error objects compatible with existing browser and worker clients.

    Args:
        request: Incoming request.
        error: Native HTTP failure.

    Returns:
        Top-level protocol error rather than FastAPI's detail wrapper.
    """
    failure = t.cast(StarletteHTTPException, error)
    body = (
        dict(failure.detail)
        if isinstance(failure.detail, dict)
        else {"error": failure.detail}
    )
    if request.url.path.startswith("/api/worker/"):
        body.setdefault("protocol_version", PROTOCOL_VERSION)
    headers = dict(failure.headers or {})
    if failure.status_code == 429:
        headers.setdefault("retry-after", "60")
    return JSONResponse(body, status_code=failure.status_code, headers=headers)


@asynccontextmanager
async def _lifespan(app: FastAPI) -> t.AsyncIterator[None]:
    """Own outbound connection pools for the application's lifetime.

    Args:
        app: Application entering or leaving service.

    Yields:
        Control while the application serves requests.
    """
    owned = app.state.http is None
    if owned:
        app.state.http = httpx.AsyncClient()
    try:
        yield
    finally:
        if app.state.redis is not None:
            await app.state.redis.aclose()
        if owned:
            await app.state.http.aclose()


async def _redis_error(request: Request, error: Exception) -> JSONResponse:
    """Return a stable public failure without exposing Redis details.

    Args:
        request: Incoming request.
        error: Redis client or server failure.

    Returns:
        Sanitised service-unavailable response.
    """
    del error
    body = {"error": "Redis is unavailable."}
    if request.url.path.startswith("/api/worker/"):
        body["protocol_version"] = PROTOCOL_VERSION
    return JSONResponse(body, status_code=503)


def create_app(
    *,
    http_client: httpx.AsyncClient | None = None,
    evaluated_models: dict[str, list[str]] | None = None,
) -> FastAPI:
    """Create the native API without importing the evaluation/ML framework.

    Args:
        http_client (optional): Supplied outbound client, otherwise lifespan-owned.
        evaluated_models (optional): Supplied generated model index.

    Returns:
        Configured FastAPI application.
    """
    application = FastAPI(
        lifespan=_lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        redirect_slashes=False,
    )
    application.state.http = http_client
    application.state.redis = None
    application.state.evaluated_models = evaluated_models
    application.add_middleware(_Transport)
    application.add_exception_handler(StarletteHTTPException, _http_error)
    application.add_exception_handler(RequestValidationError, _invalid_request)
    application.add_exception_handler(RedisError, _redis_error)
    application.add_exception_handler(TimeoutError, _redis_error)
    application.add_api_route(
        "/evaluated-models.json", _evaluated_index, methods=["GET"]
    )
    for router in (
        release.router,
        auth.router,
        coordinator.router,
        heartbeat.router,
        claim.router,
        result.router,
        release_lease.router,
        corpus.router,
        finalise.router,
        promotion.router,
        issues.router,
        hall_of_fame.router,
        submit_evaluation.router,
    ):
        application.include_router(router)
    return application


app = create_app()
