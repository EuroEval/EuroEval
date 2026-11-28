"""Validate the standalone backend authority and its static frontend proxy."""

import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values

_API_PATTERN = r"^/api(?:/((?:[^/]+?)(?:/(?:[^/]+?))*))?$"


FILES_TO_PRESERVE = ("project.json", ".env.production.local")


def build_frontend(*, project_dir: Path | None = None) -> int:
    """Prepare local Vercel state, refresh production settings, and build safely.

    Args:
        project_dir (optional): Project root; defaults to the current directory.

    Returns:
        Build or validation exit status.
    """
    project_dir = project_dir or Path.cwd()
    try:
        prepare_vercel_directory(project_dir=project_dir)
        environment_file = project_dir / ".vercel/.env.production.local"
        subprocess.run(
            [
                "vercel",
                "env",
                "pull",
                str(environment_file),
                "--environment=production",
                "--yes",
            ],
            check=True,
            capture_output=True,
            text=True,
            cwd=project_dir,
        )
        backend_origin = dotenv_values(environment_file).get("EUROEVAL_API_ORIGIN")
        validate_backend_origin(origin=backend_origin)
        assert backend_origin is not None
    except (OSError, subprocess.CalledProcessError, ValueError, RuntimeError) as error:
        print(
            f"Vercel production configuration refresh failed: {error}", file=sys.stderr
        )
        return 1

    config_path = project_dir / "vercel.json"
    original = config_path.read_bytes()
    try:
        config = json.loads(original)
        config["rewrites"] = [
            {"source": "/api/:path*", "destination": f"{backend_origin}/api/:path*"},
            *config["rewrites"],
        ]
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        build = subprocess.run(
            ["vercel", "build", "--prod", "--yes"], check=False, cwd=project_dir
        )
        if build.returncode:
            return build.returncode
        verify_vercel_routing(
            config_path=project_dir / ".vercel/output/config.json",
            origin=backend_origin,
        )
        return 0
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        print(f"Vercel frontend build preparation failed: {error}", file=sys.stderr)
        return 1
    finally:
        config_path.write_bytes(original)


def prepare_vercel_directory(*, project_dir: Path | None = None) -> None:
    """Make symlinked Vercel linkage local without copying generated output.

    Args:
        project_dir (optional): Project root; defaults to the current directory.

    Raises:
        OSError: If local configuration cannot be prepared.
        RuntimeError: If the linked Vercel directory is unavailable or invalid.
    """
    project_dir = project_dir or Path.cwd()
    vercel_dir = project_dir / ".vercel"
    if not vercel_dir.is_symlink():
        return
    try:
        source = vercel_dir.resolve(strict=True)
    except (OSError, RuntimeError) as error:
        raise RuntimeError("The .vercel symlink target is unavailable.") from error
    if not source.is_dir() or not (source / "project.json").is_file():
        raise RuntimeError("The linked .vercel directory has no project link.")
    with tempfile.TemporaryDirectory(
        prefix=".vercel-prep-", dir=project_dir
    ) as staging:
        staging_dir = Path(staging)
        for name in FILES_TO_PRESERVE:
            if (source / name).is_file():
                shutil.copy2(source / name, staging_dir / name)
        vercel_dir.unlink()
        try:
            staging_dir.rename(vercel_dir)
        except OSError:
            vercel_dir.symlink_to(source, target_is_directory=True)
            raise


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


class VerificationError(ValueError):
    """The prepared backend or emitted frontend routing is unsafe."""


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
    except (OSError, ValueError, KeyError, TypeError) as error:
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
