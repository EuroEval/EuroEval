"""Production build preparation without contacting Vercel."""

import json
import subprocess
from pathlib import Path

import pytest

from euroeval_api.frontend_deployment import build_frontend


@pytest.mark.parametrize("directory_kind", ["symlink", "directory"])
def test_build_localises_linked_vercel_configuration(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, directory_kind: str
) -> None:
    """Copy linkage and environment only, preserving shared output through build.

    Args:
        monkeypatch:
            Isolated subprocess adapter.
        tmp_path:
            Temporary project and linked Vercel directory.
        directory_kind:
            Linked or existing local Vercel configuration.
    """
    shared = tmp_path / "shared-vercel"
    shared.mkdir()
    project = {"projectId": "project-id", "orgId": "org-id"}
    (shared / "project.json").write_text(json.dumps(project))
    (shared / ".env.production.local").write_text("SECRET=value")
    shared_output = shared / "output"
    shared_output.mkdir()
    (shared_output / "marker").write_text("shared output")
    local = tmp_path / ".vercel"
    if directory_kind == "symlink":
        local.symlink_to(shared, target_is_directory=True)
    else:
        local.mkdir()
        (local / "project.json").write_text(json.dumps(project))
    original_config = b'{"rewrites":[]}'
    (tmp_path / "vercel.json").write_bytes(original_config)

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        """Return a safe origin and build output for the public workflow.

        Raises:
            AssertionError:
                If the workflow invokes an unexpected command.
        """
        if command[:3] == ["vercel", "env", "pull"]:
            path = Path(command[3])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("EUROEVAL_API_ORIGIN=https://backend.example\n")
        elif command == ["vercel", "build", "--prod", "--yes"]:
            output = tmp_path / ".vercel/output/config.json"
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(
                json.dumps(
                    {
                        "version": 3,
                        "routes": [
                            {"handle": "filesystem"},
                            {
                                "src": r"^/api(?:/((?:[^/]+?)(?:/(?:[^/]+?))*))?$",
                                "dest": "https://backend.example/api/$1",
                                "check": True,
                            },
                            {
                                "src": "^(?:/(.*))$",
                                "dest": "/index.html",
                                "check": True,
                            },
                        ],
                    }
                )
            )
        else:
            raise AssertionError(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", run)
    assert build_frontend(project_dir=tmp_path) == 0
    local = tmp_path / ".vercel"
    assert local.is_dir() and not local.is_symlink()
    assert json.loads((local / "project.json").read_text()) == project
    assert (local / ".env.production.local").read_text() == (
        "EUROEVAL_API_ORIGIN=https://backend.example\n"
    )
    assert (local / "output/config.json").is_file()
    assert not (local / "output/marker").exists()
    assert (shared / ".env.production.local").read_text() == "SECRET=value"
    assert (tmp_path / "vercel.json").read_bytes() == original_config
    assert (shared_output / "marker").read_text() == "shared output"


@pytest.mark.parametrize("outcome", ["success", "build_failure", "wrong_proxy"])
def test_build_prepares_proxy_and_restores_source(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, outcome: str
) -> None:
    """Use production authority, verify output, and restore every source artifact.

    Args:
        monkeypatch:
            Isolated environment and subprocess adapter.
        tmp_path:
            Temporary project.
        outcome:
            External build outcome.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("EUROEVAL_VERSION", raising=False)
    originals = {
        Path(
            "vercel.json"
        ): b'{"rewrites":[{"source":"/(.*)","destination":"/index.html"}]}'
    }
    for path, content in originals.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        """Model production config and emitted build output.

        Args:
            command:
                External command.
            kwargs:
                Subprocess options.

        Returns:
            External process completion.

        Raises:
            AssertionError:
                For unexpected commands.
        """
        if command[:3] == ["vercel", "env", "pull"]:
            path = Path(command[3])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                "EUROEVAL_VERSION=18.4.0\nEUROEVAL_API_ORIGIN=https://backend.example\n"
            )
        elif command == ["vercel", "build", "--prod", "--yes"]:
            prepared = json.loads(Path("vercel.json").read_text())
            assert prepared["rewrites"][0] == {
                "source": "/api/:path*",
                "destination": "https://backend.example/api/:path*",
            }
            destination = (
                "https://wrong.example"
                if outcome == "wrong_proxy"
                else "https://backend.example"
            )
            output = Path(".vercel/output/config.json")
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(
                json.dumps(
                    {
                        "version": 3,
                        "routes": [
                            {"handle": "filesystem"},
                            {
                                "src": r"^/api(?:/((?:[^/]+?)(?:/(?:[^/]+?))*))?$",
                                "dest": destination + "/api/$1",
                                "check": True,
                            },
                            {
                                "src": "^(?:/(.*))$",
                                "dest": "/index.html",
                                "check": True,
                            },
                        ],
                    }
                )
            )
            return subprocess.CompletedProcess(
                command, 9 if outcome == "build_failure" else 0
            )
        else:
            raise AssertionError(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", run)
    assert (
        build_frontend()
        == {"success": 0, "build_failure": 9, "wrong_proxy": 1}[outcome]
    )
    assert {path: path.read_bytes() for path in originals} == originals


@pytest.mark.parametrize("target_state", ["missing", "no_project"])
def test_build_rejects_invalid_link_before_external_command(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, target_state: str
) -> None:
    """Keep an invalid Vercel link intact and stop before external commands.

    Args:
        monkeypatch:
            Isolated subprocess adapter.
        tmp_path:
            Temporary project.
        target_state:
            Kind of invalid link target.
    """
    target = tmp_path / "shared"
    if target_state == "no_project":
        target.mkdir()
    link = tmp_path / ".vercel"
    link.symlink_to(target, target_is_directory=True)
    (tmp_path / "vercel.json").write_text('{"rewrites":[]}')

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        """Fail if invalid local state reaches Vercel.

        Raises:
            AssertionError:
                If an external command is attempted.
        """
        raise AssertionError(command)

    monkeypatch.setattr(subprocess, "run", run)
    assert build_frontend(project_dir=tmp_path) == 1
    assert link.is_symlink()


@pytest.mark.parametrize(
    "origin",
    [
        None,
        "http://backend.example",
        "https://euroeval.com:443",
        "https://www.euroeval.com.",
        "https://user@backend.example",
        "https://backend.example/path",
        "https://backend.example:99999",
        "https://backend.example?token=x",
    ],
)
def test_invalid_backend_stops_before_build(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, origin: str | None
) -> None:
    """Do not generate or build with missing, looping or malformed backend authority.

    Args:
        monkeypatch:
            Isolated environment and external adapter.
        tmp_path:
            Empty project.
        origin:
            Invalid production origin.
    """
    monkeypatch.chdir(tmp_path)

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        """Expose only production environment retrieval.

        Args:
            command:
                Expected environment retrieval.
            kwargs:
                Subprocess options.

        Returns:
            Successful configuration retrieval.
        """
        assert command[:3] == ["vercel", "env", "pull"]
        path = Path(command[3])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "EUROEVAL_VERSION=18.4.0\n"
            + (f"EUROEVAL_API_ORIGIN={origin}\n" if origin else "")
        )
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", run)
    assert build_frontend() == 1
