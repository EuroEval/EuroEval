"""Validate the standalone backend authority and its static frontend proxy."""

import json
import re
from pathlib import Path
from urllib.parse import urlsplit

_API_PATTERN = r"^/api(?:/((?:[^/]+?)(?:/(?:[^/]+?))*))?$"


def verify_vercel_routing(*, config_path: Path, origin: str) -> None:
    """Require the configured proxy ahead of SPA fallback with no local API assets.

    Args:
        config_path:
            Vercel Build Output API configuration.
        origin:
            Authoritative production backend origin.

    Raises:
        VerificationError:
            If output is malformed, shadows the proxy or retains local handlers.
    """
    validate_backend_origin(origin=origin)
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        routes = config["routes"]
        if not isinstance(routes, list) or not all(isinstance(r, dict) for r in routes):
            raise VerificationError("Invalid routes")
    except (OSError, UnicodeError, ValueError, KeyError, TypeError) as error:
        raise VerificationError("Invalid emitted routing configuration") from error
    api_indices = [
        i for i, route in enumerate(routes) if route.get("src") == _API_PATTERN
    ]
    if len(api_indices) != 1:
        raise VerificationError("Expected exactly one standalone API proxy")
    index = api_indices[0]
    if routes[index].get("dest") != f"{origin}/api/$1":
        raise VerificationError("API proxy does not match the production backend")
    if any("dest" in route for route in routes[:index]):
        raise VerificationError("A preceding rewrite can shadow the API proxy")
    if not any(route.get("dest") == "/index.html" for route in routes[index + 1 :]):
        raise VerificationError("SPA fallback must follow the API proxy")
    if any(
        "api" in str(route.get("src", "")).lower()
        for i, route in enumerate(routes)
        if i != index
    ):
        raise VerificationError("Unexpected additional API route")
    output = config_path.parent
    if list((output / "functions").rglob("*.func")) or (output / "static/api").exists():
        raise VerificationError(
            "Local API functions or static assets shadow the backend"
        )


class VerificationError(ValueError):
    """The prepared backend or emitted frontend routing is unsafe."""


def validate_backend_origin(*, origin: str | None) -> None:
    """Require a standalone HTTPS origin without frontend routing loops.

    Args:
        origin:
            Configured backend origin.

    Raises:
        VerificationError:
            If the origin is missing, malformed or points back to the frontend.
    """
    try:
        parsed = urlsplit(origin or "")
        port = parsed.port
        host = (parsed.hostname or "").lower().rstrip(".")
        valid = (
            parsed.scheme == "https"
            and bool(host)
            and re.fullmatch(r"[a-z0-9.-]+", host) is not None
            and parsed.username is None
            and parsed.password is None
            and not parsed.path
            and not parsed.query
            and not parsed.fragment
            and (port is None or 1 <= port <= 65535)
            and host not in {"euroeval.com", "www.euroeval.com"}
        )
    except ValueError as error:
        raise VerificationError("Invalid EUROEVAL_API_ORIGIN") from error
    if not valid:
        raise VerificationError("Missing or invalid EUROEVAL_API_ORIGIN")
