"""Public outcomes for Cloudflare Pages frontend deployment."""

import subprocess
from pathlib import Path

import pytest

from euroeval_api.frontend_deployment import (
    VerificationError,
    build_frontend,
    deploy_frontend,
    verify_static_frontend,
)


def test_build_stops_when_pnpm_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Propagate build failures without treating stale output as a success."""
    monkeypatch.setattr(
        "euroeval_api.frontend_deployment.subprocess.run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 7),
    )
    assert build_frontend(project_dir=tmp_path) == 7


def test_deploy_rejects_invalid_artifact_before_upload(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Never upload an incomplete build artifact."""
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "token")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "account")
    monkeypatch.setenv("CLOUDFLARE_PAGES_PROJECT", "euroeval")
    monkeypatch.setattr(
        "euroeval_api.frontend_deployment.subprocess.run",
        lambda *args, **kwargs: pytest.fail("upload must not start"),
    )
    assert deploy_frontend(project_dir=tmp_path) == 1


def test_deploy_uses_isolated_verified_snapshot(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Run the installed Wrangler CLI outside the checkout against a verified copy."""
    static_site(tmp_path / "dist")
    wrangler = tmp_path / "node_modules/.bin/wrangler"
    wrangler.parent.mkdir(parents=True)
    wrangler.write_text("#!/bin/sh\\n", encoding="utf-8")
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    for name, value in (
        ("CLOUDFLARE_ACCOUNT_ID", "account"),
        ("CLOUDFLARE_PAGES_PROJECT", "euroeval"),
    ):
        monkeypatch.setenv(name, value)

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        """Return a revision or inspect the externally submitted snapshot."""
        if command[0] == "git":
            return subprocess.CompletedProcess(command, 0, stdout="revision", stderr="")
        snapshot = Path(command[command.index("deploy") + 1])
        assert kwargs["cwd"] != tmp_path
        assert (snapshot / "assets/app.js").is_file()
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr("euroeval_api.frontend_deployment.subprocess.run", run)

    assert deploy_frontend(project_dir=tmp_path) == 0


def static_site(path: Path) -> None:
    """Create a minimal complete Pages artifact."""
    path.mkdir(exist_ok=True)
    (path / "index.html").write_text('<html><link href="/assets/app.css"></html>')
    (path / "_headers").write_text("/*\\n  X-Content-Type-Options: nosniff\\n")
    assets = path / "assets"
    assets.mkdir(exist_ok=True)
    (assets / "app.js").write_text("document.body.dataset.ready = 'true'")
    (assets / "app.css").write_text("body { color: black }")


@pytest.mark.parametrize(
    ("target", "deployment_command"),
    [
        ("frontend", "python src/scripts/deploy_pages_frontend.py"),
        ("leaderboards", "python src/scripts/collect_evaluation_results.py"),
        (
            "force-leaderboards",
            "python src/scripts/collect_evaluation_results.py --force",
        ),
    ],
)
def test_make_frontend_overrides_inherited_cloudflare_project(
    tmp_path: Path, target: str, deployment_command: str
) -> None:
    """Deploy through the public make target to its configured Pages project."""
    home = tmp_path / "home"
    home.mkdir()
    stub_bin = tmp_path / "stubbin"
    stub_bin.mkdir()
    record = tmp_path / "deployment-targets.txt"
    uv = stub_bin / "uv"
    uv.write_text(
        f"#!/bin/sh\nprintf '%s\\n' \"$*|$CLOUDFLARE_PAGES_PROJECT\" >> '{record}'\n",
        encoding="utf-8",
    )
    uv.chmod(0o755)
    environment = {
        "HOME": str(home),
        "PATH": f"{stub_bin}:/usr/bin:/bin",
        "CLOUDFLARE_PAGES_PROJECT": "euroeval",
    }

    subprocess.run(
        ["make", "-f", str(Path(__file__).parents[2] / "makefile"), target],
        cwd=Path(__file__).parents[2],
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )

    assert f"{deployment_command}|euroeval-git" in record.read_text(encoding="utf-8")


@pytest.mark.parametrize("entry", ["_worker.js", "wrangler.toml", ".env"])
def test_verification_rejects_executable_or_secret_output(
    tmp_path: Path, entry: str
) -> None:
    """Reject Pages worker/configuration and secret files."""
    static_site(tmp_path)
    (tmp_path / entry).write_text("unsafe")
    with pytest.raises(VerificationError):
        verify_static_frontend(dist_dir=tmp_path)


def test_verification_rejects_pages_functions(tmp_path: Path) -> None:
    """Reject function output despite an otherwise complete static site."""
    static_site(tmp_path)
    (tmp_path / "functions/api/worker.js").parent.mkdir(parents=True)
    (tmp_path / "functions/api/worker.js").write_text("export default {}")
    with pytest.raises(VerificationError):
        verify_static_frontend(dist_dir=tmp_path)


@pytest.mark.parametrize("directory_link", [False, True])
def test_verification_rejects_symlinks(tmp_path: Path, directory_link: bool) -> None:
    """Refuse symlinked files and directories in the upload snapshot."""
    static_site(tmp_path)
    link = tmp_path / "assets/external"
    target = tmp_path / "index.html" if not directory_link else tmp_path / "assets"
    link.symlink_to(target)
    with pytest.raises(VerificationError):
        verify_static_frontend(dist_dir=tmp_path)


def test_verification_rejects_worker_directories(tmp_path: Path) -> None:
    """Reject worker output directories, even when they contain no files."""
    static_site(tmp_path)
    (tmp_path / "_worker.js").mkdir()
    with pytest.raises(VerificationError):
        verify_static_frontend(dist_dir=tmp_path)
