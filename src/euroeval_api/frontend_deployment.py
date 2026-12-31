"""Build, verify and deploy the static EuroEval frontend."""

import os
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

MAX_FILES = 20_000
MAX_FILE_SIZE = 25 * 1024 * 1024


def build_frontend(*, project_dir: Path | None = None, local_data: bool = False) -> int:
    """Build and verify the complete static frontend in ``dist/``.

    Args:
        project_dir (optional): Project root; defaults to the current directory.
        local_data: Ignore published snapshots and require locally generated data.

    Returns:
        Build or validation exit status.
    """
    root = project_dir or Path.cwd()
    env = os.environ.copy()
    if local_data:
        env.pop("CF_PAGES", None)
        env.pop("EUROEVAL_USE_PUBLISHED_DATA", None)
    build = subprocess.run(["pnpm", "run", "build"], check=False, cwd=root, env=env)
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
    if dist_dir.is_symlink() or not dist_dir.is_dir():
        raise VerificationError("dist/ must be a real directory")
    if not (dist_dir / "index.html").is_file():
        raise VerificationError("dist/ must contain index.html")
    if not (dist_dir / "_headers").is_file():
        raise VerificationError("dist/ must contain Cloudflare Pages _headers")

    forbidden_parts = {"functions", "api"}
    forbidden_names = {".npmrc", ".dev.vars", "_worker.js", "_routes.json"}
    files: list[Path] = []
    directories = [dist_dir]
    while directories:
        directory = directories.pop()
        for path in directory.iterdir():
            relative = path.relative_to(dist_dir)
            if path.is_symlink():
                raise VerificationError(f"Symlinks are not allowed: {relative}")
            name = path.name.lower()
            if any(part.lower() in forbidden_parts for part in relative.parts):
                raise VerificationError(f"Unexpected API/function output: {relative}")
            if (
                name in forbidden_names
                or name.startswith(".env")
                or name.startswith("wrangler.")
            ):
                raise VerificationError(f"Forbidden deployment file: {relative}")
            if path.is_dir():
                directories.append(path)
            elif path.is_file():
                files.append(path)
            else:
                raise VerificationError(f"Unsupported output entry: {relative}")

    if len(files) > MAX_FILES:
        raise VerificationError(f"Static output exceeds {MAX_FILES} files")
    javascript: list[Path] = []
    stylesheets: list[Path] = []
    for path in files:
        relative = path.relative_to(dist_dir)
        metadata = path.stat()
        if metadata.st_size > MAX_FILE_SIZE:
            raise VerificationError(f"Static file exceeds 25 MiB: {relative}")
        if metadata.st_mode & 0o111:
            raise VerificationError(f"Executable output is not allowed: {relative}")
        if re.search(r"\.(?:sh|bash|zsh|py|pyc|exe|dll|so|dylib)$", path.name, re.I):
            raise VerificationError(f"Executable output is not allowed: {relative}")
        javascript.extend([path] if path.suffix == ".js" else [])
        stylesheets.extend([path] if path.suffix == ".css" else [])

    if not javascript or not stylesheets:
        raise VerificationError(
            "Static output must include application JavaScript and CSS"
        )


class VerificationError(ValueError):
    """The emitted static frontend is incomplete or unsafe."""


def deploy_frontend(*, project_dir: Path | None = None) -> int:
    """Publish the verified static site to Sparkie without recreating containers.

    Args:
        project_dir: Project root; defaults to the current directory.

    Returns:
        Zero after the uploaded release is serving on the public website.
    """
    root = project_dir or Path.cwd()
    remote_root = ".config/euroeval/api-compose/website"
    release = f"releases/{uuid.uuid4().hex}"
    try:
        with tempfile.TemporaryDirectory(prefix="euroeval-site-") as temporary:
            site = Path(temporary) / "site"
            shutil.copytree(root / "dist", site, symlinks=True)
            verify_static_frontend(dist_dir=site)
            subprocess.run(
                [
                    "rsync",
                    "-rt",
                    "--chmod=Da+rx,Fa+r",
                    f"{site}/",
                    f"sparkie:{remote_root}/{release}/",
                ],
                check=True,
            )
            subprocess.run(
                [
                    "ssh",
                    "-o",
                    "BatchMode=yes",
                    "sparkie",
                    f"cd {remote_root} && flock .publish.lock bash -s -- {release}",
                ],
                input=_PROMOTE_RELEASE,
                text=True,
                check=True,
            )
    except (OSError, subprocess.CalledProcessError, VerificationError) as error:
        print(f"Sparkie website deploy failed: {error}", file=sys.stderr)
        return 1
    return 0


_PROMOTE_RELEASE = """
set -euo pipefail
release=$1
previous=$(readlink current)
test -s "$release/index.html"
test -s "$release/leaderboard-data/manifest.json"
ln -s "$release" "$release.pending"
mv -Tf "$release.pending" current
if ! curl -fsS --max-time 10 https://euroeval.com/ | cmp -s - "$release/index.html" ||
   ! curl -fsS --max-time 10 https://euroeval.com/leaderboard-data/manifest.json |
      cmp -s - "$release/leaderboard-data/manifest.json"; then
    ln -s "$previous" "$release.pending"
    mv -Tf "$release.pending" current
    exit 1
fi
"""


def deploy_pages_frontend(*, project_dir: Path | None = None) -> int:
    """Upload the verified static artifact to the configured Pages production site.

    Requires ``CLOUDFLARE_ACCOUNT_ID`` and ``CLOUDFLARE_PAGES_PROJECT``, plus
    Wrangler login or ``CLOUDFLARE_API_TOKEN`` for authentication. The Pages upload
    is isolated from the checkout, targets the production ``main`` branch, and
    records the current Git revision.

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
        required = ("CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_PAGES_PROJECT")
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
        wrangler = root / "node_modules/.bin/wrangler"
        if not wrangler.is_file():
            raise VerificationError("Installed Wrangler CLI was not found")
        wrangler = wrangler.resolve()
        with tempfile.TemporaryDirectory(prefix="euroeval-pages-") as temporary:
            working_directory = Path(temporary).resolve()
            if working_directory.is_relative_to(root.resolve()):
                raise VerificationError(
                    "Temporary deployment directory must be outside the checkout"
                )
            isolated = working_directory / "site"
            shutil.copytree(root / "dist", isolated, symlinks=True)
            verify_static_frontend(dist_dir=isolated)
            command = [
                str(wrangler),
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
            result = subprocess.run(
                command, check=False, cwd=working_directory, stdin=subprocess.DEVNULL
            )
            return result.returncode
    except (OSError, subprocess.CalledProcessError, VerificationError) as error:
        print(f"Cloudflare Pages deploy failed: {error}", file=sys.stderr)
        return 1
