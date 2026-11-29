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


def test_verification_rejects_pages_functions(tmp_path: Path) -> None:
    """Reject function output despite an otherwise complete static site."""
    static_site(tmp_path)
    (tmp_path / "functions/api/worker.js").parent.mkdir(parents=True)
    (tmp_path / "functions/api/worker.js").write_text("export default {}")
    with pytest.raises(VerificationError):
        verify_static_frontend(dist_dir=tmp_path)


def static_site(path: Path) -> None:
    """Create a minimal complete Pages artifact."""
    path.mkdir(parents=True)
    (path / "index.html").write_text("<html></html>")
    (path / "_headers").write_text("/*\\n  X-Content-Type-Options: nosniff\\n")
