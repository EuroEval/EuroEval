"""Verify the emitted Vercel build routing configuration."""

import argparse
import json
import logging
from pathlib import Path

LOGGER = logging.getLogger(__name__)
DEFAULT_CONFIG = Path(".vercel/output/config.json")


def main(argv: list[str] | None = None) -> int:
    """Verify emitted routing configuration and return a process status.

    Args:
        argv (optional): Command-line arguments. Defaults to process arguments.

    Returns:
        Zero when verification succeeds, otherwise one.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--origin", required=True)
    arguments = parser.parse_args(argv)
    try:
        verify_vercel_routing(config_path=arguments.config, origin=arguments.origin)
    except VerificationError as error:
        LOGGER.error("%s", error)
        return 1
    return 0


def verify_vercel_routing(*, config_path: Path, origin: str) -> None:
    """Check exact backend routing precedes static and SPA fallback routes.

    Args:
        config_path: Emitted Vercel Build Output API configuration.
        origin: Configured standalone backend origin.

    Raises:
        VerificationError: If emitted routing is missing or unsafe.
    """
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        routes = config["routes"]
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError) as error:
        raise VerificationError(
            f"Invalid emitted routing configuration: {config_path}"
        ) from error
    api_routes = [
        route for route in routes if route.get("src") in {"/api/(.*)", "^/api/(.*)$"}
    ]
    if len(api_routes) != 1 or api_routes[0].get("dest") != f"{origin}/api/$1":
        raise VerificationError(
            "Emitted API route does not match configured backend origin"
        )
    api_index = routes.index(api_routes[0])
    filesystem = next(
        (i for i, route in enumerate(routes) if "handle" in route), len(routes)
    )
    spa_indices = [
        i for i, route in enumerate(routes) if route.get("dest") == "/index.html"
    ]
    if (
        filesystem <= api_index
        or not spa_indices
        or any(i <= api_index for i in spa_indices)
    ):
        raise VerificationError(
            "API route must precede filesystem and SPA fallback routes"
        )
    if any(
        "api" in str(route.get("src", "")).lower() and i != api_index
        for i, route in enumerate(routes)
    ):
        raise VerificationError(
            "Unexpected local API route remains in emitted configuration"
        )


class VerificationError(ValueError):
    """Raised when emitted routing is not the expected deployment."""
