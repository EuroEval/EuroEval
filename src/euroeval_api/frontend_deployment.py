"""Prepare and verify static frontend deployments on Vercel."""

import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

FILES_TO_PRESERVE = ("project.json", ".env.production.local")


def build_frontend(*, project_dir: Path | None = None) -> int:
    """Prepare local Vercel state, build the static frontend, and verify routing.

    Args:
        project_dir (optional): Project root; defaults to the current directory.

    Returns:
        Build or validation exit status.
    """
    project_dir = project_dir or Path.cwd()
    try:
        prepare_vercel_directory(project_dir=project_dir)
        build = subprocess.run(
            ["vercel", "build", "--prod", "--yes"], check=False, cwd=project_dir
        )
        if build.returncode:
            return build.returncode
        verify_static_frontend(config_path=project_dir / ".vercel/output/config.json")
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Vercel frontend build preparation failed: {error}", file=sys.stderr)
        return 1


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


def verify_static_frontend(*, config_path: Path) -> None:
    """Require SPA routing and reject API routes or local API handlers/assets.

    Args:
        config_path: Vercel Build Output API configuration.

    Raises:
        VerificationError: If output is malformed or contains API routing or assets.
    """
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        routes = config["routes"]
        if not isinstance(routes, list) or not all(
            isinstance(route, dict) for route in routes
        ):
            raise VerificationError("Invalid routes")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise VerificationError("Invalid emitted routing configuration") from error

    for route in routes:
        source = str(route.get("src", ""))
        destination = str(route.get("dest", ""))
        # Vercel's static error fallback excludes API paths rather than serving them.
        if (
            source == "^(?!/api).*$"
            and destination == "/404.html"
            and route.get("status") == 404
        ):
            continue
        if re.search(r"api", source, re.IGNORECASE) or re.search(
            r"(?:^|/)api(?:/|$)", destination, re.IGNORECASE
        ):
            raise VerificationError("Unexpected API route in static frontend output")
    if not any(route.get("dest") == "/index.html" for route in routes):
        raise VerificationError("SPA fallback to /index.html is required")

    output = config_path.parent
    if list((output / "functions").rglob("*.func")) or (output / "static/api").exists():
        raise VerificationError(
            "Static frontend output contains local API handlers/assets"
        )


class VerificationError(ValueError):
    """The emitted static frontend routing or assets are unsafe."""
