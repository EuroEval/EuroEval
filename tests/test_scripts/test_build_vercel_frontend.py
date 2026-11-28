"""Static production build preparation without contacting Vercel."""

import json
import subprocess
from pathlib import Path

import pytest

from euroeval_api.frontend_deployment import build_frontend


@pytest.mark.parametrize("target_state", ["missing", "no_project"])
def test_build_rejects_invalid_link_before_build(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, target_state: str
) -> None:
    """Keep an invalid Vercel link intact and stop before build.

    Args:
        monkeypatch: Isolated subprocess adapter.
        tmp_path: Temporary project.
        target_state: Kind of invalid link target.
    """
    target = tmp_path / "shared"
    if target_state == "no_project":
        target.mkdir()
    link = tmp_path / ".vercel"
    link.symlink_to(target, target_is_directory=True)

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        """Fail if invalid local state reaches Vercel.

        Raises:
            AssertionError: If an external command is attempted.
        """
        raise AssertionError(command)

    monkeypatch.setattr(subprocess, "run", run)
    assert build_frontend(project_dir=tmp_path) == 1
    assert link.is_symlink()


@pytest.mark.parametrize("outcome", ["build_failure", "api_proxy"])
def test_build_reports_failures_and_preserves_vercel_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, outcome: str
) -> None:
    """Report Vercel or unsafe-output failures without editing source config.

    Args:
        monkeypatch: Isolated subprocess adapter.
        tmp_path: Temporary project.
        outcome: External build failure or unsafe API proxy output.
    """
    monkeypatch.chdir(tmp_path)
    original = b'{"rewrites":[]}'
    Path("vercel.json").write_bytes(original)

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        """Model build output for the selected public outcome.

        Args:
            command: External command.
            kwargs: Subprocess options.

        Returns:
            External process completion.
        """
        assert command == ["vercel", "build", "--prod", "--yes"]
        if outcome == "build_failure":
            return subprocess.CompletedProcess(command, 9)
        output = Path(".vercel/output/config.json")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(
                {
                    "routes": [
                        {
                            "src": "^/api/(.*)$",
                            "dest": "https://api.euroeval.com/api/$1",
                        },
                        {"src": "^/(.*)$", "dest": "/index.html"},
                    ]
                }
            )
        )
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", run)
    assert build_frontend() == {"build_failure": 9, "api_proxy": 1}[outcome]
    assert Path("vercel.json").read_bytes() == original


def test_build_uses_project_link_without_backend_configuration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Build static output without pulling env or mutating source config.

    Args:
        monkeypatch: Isolated subprocess adapter.
        tmp_path: Temporary project and linked Vercel directory.
    """
    shared = tmp_path / "shared-vercel"
    shared.mkdir()
    project = {"projectId": "project-id", "orgId": "org-id"}
    (shared / "project.json").write_text(json.dumps(project))
    (shared / ".env.production.local").write_text("SECRET=value")
    shared_output = shared / "output"
    shared_output.mkdir()
    (shared_output / "marker").write_text("shared output")
    (tmp_path / ".vercel").symlink_to(shared, target_is_directory=True)
    source_config = b'{"rewrites":[{"source":"/(.*)","destination":"/index.html"}]}'
    (tmp_path / "vercel.json").write_bytes(source_config)
    commands: list[list[str]] = []

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        """Model a successful Vercel static build.

        Args:
            command: External command.
            kwargs: Subprocess options.

        Returns:
            External process completion.

        Raises:
            AssertionError: If the workflow invokes an unexpected command.
        """
        commands.append(command)
        if command == ["vercel", "build", "--prod", "--yes"]:
            output = tmp_path / ".vercel/output/config.json"
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(
                json.dumps(
                    {
                        "version": 3,
                        "routes": [
                            {"handle": "filesystem"},
                            {"src": "^(?:/(.*))$", "dest": "/index.html"},
                        ],
                    }
                )
            )
            return subprocess.CompletedProcess(command, 0)
        raise AssertionError(command)

    monkeypatch.setattr(subprocess, "run", run)
    assert build_frontend(project_dir=tmp_path) == 0
    assert commands == [["vercel", "build", "--prod", "--yes"]]
    assert json.loads((tmp_path / ".vercel/project.json").read_text()) == project
    assert not (tmp_path / ".vercel/output/marker").exists()
    assert (shared / ".env.production.local").read_text() == "SECRET=value"
    assert (shared_output / "marker").read_text() == "shared output"
    assert (tmp_path / "vercel.json").read_bytes() == source_config
