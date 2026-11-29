"""Build, verify and deploy the static EuroEval frontend to Cloudflare Pages."""

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

MAX_FILES = 20_000
MAX_FILE_SIZE = 25 * 1024 * 1024


def build_frontend(*, project_dir: Path | None = None) -> int:
    """Build and verify the complete static frontend in ``dist/``.

    Args:
        project_dir (optional): Project root; defaults to the current directory.

    Returns:
        Build or validation exit status.
    """
    root = project_dir or Path.cwd()
    build = subprocess.run(["pnpm", "run", "build"], check=False, cwd=root)
    if build.returncode:
        return build.returncode
    try:
        verify_static_frontend(dist_dir=root / "dist")
    except VerificationError as error:
        print(
            f"Cloudflare Pages frontend verification failed: {error}", file=sys.stderr
        )
        return 1
    return 0


def verify_static_frontend(*, dist_dir: Path) -> None:
    """Require a complete, bounded static SPA with no deployable functions.

    Args:
        dist_dir: Vite production output directory.

    Raises:
        VerificationError: If the output is incomplete, unsafe or oversized.
    """
    if not dist_dir.is_dir() or not (dist_dir / "index.html").is_file():
        raise VerificationError("dist/ must contain index.html")
    if not (dist_dir / "_headers").is_file():
        raise VerificationError("dist/ must contain Cloudflare Pages _headers")

    files = [path for path in dist_dir.rglob("*") if path.is_file()]
    if len(files) > MAX_FILES:
        raise VerificationError(f"Static output exceeds {MAX_FILES} files")
    forbidden_parts = {"functions", "api"}
    for path in files:
        relative = path.relative_to(dist_dir)
        if any(part.lower() in forbidden_parts for part in relative.parts):
            raise VerificationError(f"Unexpected API/function output: {relative}")
        metadata = path.stat()
        if metadata.st_size > MAX_FILE_SIZE:
            raise VerificationError(f"Static file exceeds 25 MiB: {relative}")
        if metadata.st_mode & 0o111:
            raise VerificationError(f"Executable output is not allowed: {relative}")
        if re.search(r"\.(?:sh|bash|zsh|py|pyc|exe|dll|so|dylib)$", path.name, re.I):
            raise VerificationError(f"Executable output is not allowed: {relative}")


class VerificationError(ValueError):
    """The emitted static frontend is incomplete or unsafe."""


def deploy_frontend(*, project_dir: Path | None = None) -> int:
    """Upload the verified static artifact to the configured Pages production site.

    Requires ``CLOUDFLARE_API_TOKEN``, ``CLOUDFLARE_ACCOUNT_ID`` and
    ``CLOUDFLARE_PAGES_PROJECT``. The Pages upload is isolated from the checkout,
    targets the production ``main`` branch, and records the current Git revision.

    Args:
        project_dir (optional): Project root; defaults to the current directory.

    Returns:
        Wrangler's exit status, or one for configuration/verification failures.

    Raises:
        VerificationError:
            If the artifact fails static-output verification.
    """
    root = project_dir or Path.cwd()
    try:
        verify_static_frontend(dist_dir=root / "dist")
        required = (
            "CLOUDFLARE_API_TOKEN",
            "CLOUDFLARE_ACCOUNT_ID",
            "CLOUDFLARE_PAGES_PROJECT",
        )
        missing = [name for name in required if not os.environ.get(name)]
        if missing:
            raise VerificationError(
                f"Missing required configuration: {', '.join(missing)}"
            )
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            cwd=root,
        ).stdout.strip()
        with tempfile.TemporaryDirectory(prefix="euroeval-pages-") as temporary:
            isolated = Path(temporary) / "site"
            shutil.copytree(root / "dist", isolated)
            command = [
                "pnpm",
                "exec",
                "wrangler",
                "pages",
                "deploy",
                str(isolated),
                "--project-name",
                os.environ["CLOUDFLARE_PAGES_PROJECT"],
                "--branch",
                "main",
                "--commit-hash",
                revision,
            ]
            result = subprocess.run(command, check=False, cwd=root)
            return result.returncode
    except (OSError, subprocess.CalledProcessError, VerificationError) as error:
        print(f"Cloudflare Pages deploy failed: {error}", file=sys.stderr)
        return 1
