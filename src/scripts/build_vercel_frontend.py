"""Build the frontend with its verified backend proxy origin."""

import json
import subprocess
import sys
from pathlib import Path

from dotenv import dotenv_values

from euroeval_api.frontend_deployment import (
    validate_backend_origin,
    verify_vercel_routing,
)


def main() -> int:
    """Build the frontend using the configured production API origin.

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
        backend_origin = values.get("EUROEVAL_API_ORIGIN")
        validate_backend_origin(origin=backend_origin)
        assert backend_origin is not None
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        print(
            f"Vercel production configuration refresh failed: {error}", file=sys.stderr
        )
        return 1

    vercel_config = Path("vercel.json")
    original_vercel_config = vercel_config.read_bytes()
    try:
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


def _prepare_routing_config(*, path: Path, origin: str) -> None:
    """Add the backend proxy before the existing SPA fallback.

    Args:
        path:
            Temporary Vercel source configuration.
        origin:
            Validated backend origin.
    """
    config = json.loads(path.read_text(encoding="utf-8"))
    rewrites = config["rewrites"]
    config["rewrites"] = [
        {"source": "/api/:path*", "destination": f"{origin}/api/:path*"},
        *rewrites,
    ]
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
