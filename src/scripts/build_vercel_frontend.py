"""Build the frontend against the version configured for Vercel Production."""

import ipaddress
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values

from src.scripts.verify_vercel_functions import verify_vercel_routing

POLICY_PATHS = (
    Path("api/worker/scope-policy.json"),
    Path("api/worker/_lib/scope-policy.generated.ts"),
)


def main() -> int:
    """Build with production-versioned policies while preserving source artifacts.

    Returns:
        Exit status from the Vercel build, or one when configuration is invalid.
    """
    environment_file = Path(".vercel/.env.production.local")
    try:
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
        )
        values = dotenv_values(environment_file)
        production_version = values.get("EUROEVAL_VERSION")
        backend_origin = values.get("EUROEVAL_API_ORIGIN")
        requested_version = os.environ.get("EUROEVAL_VERSION")
        if not production_version:
            print(
                "Vercel Production EUROEVAL_VERSION is missing; "
                "frontend build stopped.",
                file=sys.stderr,
            )
            return 1
        if requested_version and requested_version != production_version:
            print(
                "EUROEVAL_VERSION override does not match Vercel Production; "
                "frontend build stopped.",
                file=sys.stderr,
            )
            return 1
        if not _valid_backend_origin(backend_origin):
            print(
                "Vercel Production EUROEVAL_API_ORIGIN is missing or invalid; "
                "frontend build stopped.",
                file=sys.stderr,
            )
            return 1
        version = requested_version or production_version
        assert backend_origin is not None
    except (OSError, subprocess.CalledProcessError) as error:
        print(
            f"Vercel production configuration refresh failed: {error}", file=sys.stderr
        )
        return 1

    vercel_config = Path("vercel.json")
    original_vercel_config = vercel_config.read_bytes()
    original_policies = [path.read_bytes() for path in POLICY_PATHS]
    try:
        subprocess.run(
            [
                "uv",
                "run",
                "python",
                "src/scripts/generate_volunteer_scope_policy.py",
                "--version",
                version,
            ],
            check=True,
        )
        _prepare_routing_config(path=vercel_config, origin=backend_origin)
        build = subprocess.run(["vercel", "build", "--prod", "--yes"], check=False)
        if build.returncode:
            return build.returncode
        verify_vercel_routing(
            config_path=Path(".vercel/output/config.json"), origin=backend_origin
        )
        return 0
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        print(f"Vercel frontend build preparation failed: {error}", file=sys.stderr)
        return 1
    finally:
        vercel_config.write_bytes(original_vercel_config)
        for path, contents in zip(POLICY_PATHS, original_policies, strict=True):
            path.write_bytes(contents)


def _prepare_routing_config(*, path: Path, origin: str) -> None:
    """Add the backend proxy before the existing SPA fallback."""
    config = json.loads(path.read_text(encoding="utf-8"))
    rewrites = config["rewrites"]
    config["rewrites"] = [
        {"source": "/api/:path*", "destination": f"{origin}/api/:path*"},
        *rewrites,
    ]
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def _valid_backend_origin(origin: str | None) -> bool:
    """Return whether the backend is an isolated HTTPS origin."""
    if not origin:
        return False
    try:
        parsed = urlsplit(origin)
        hostname = parsed.hostname
    except ValueError:
        return False
    if (
        parsed.scheme != "https"
        or not hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path
        or parsed.query
        or parsed.fragment
    ):
        return False
    host = hostname.lower().rstrip(".")
    if host in {"euroeval.com", "www.euroeval.com"}:
        return False
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return bool(host)
    return True


if __name__ == "__main__":
    raise SystemExit(main())
