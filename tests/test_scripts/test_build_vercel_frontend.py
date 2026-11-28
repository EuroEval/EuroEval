"""Production build preparation without contacting Vercel."""

import json
import subprocess
from pathlib import Path

import pytest

from src.scripts import build_vercel_frontend as build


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
    originals.update({path: b"development-policy" for path in build.POLICY_PATHS})
    for path, content in originals.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        """Model production config, policy generation and emitted build output.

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
        elif "src/scripts/generate_volunteer_scope_policy.py" in command:
            assert command[-1] == "18.4.0"
            for path in build.POLICY_PATHS:
                path.write_text("production-policy")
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

    monkeypatch.setattr(build.subprocess, "run", run)
    assert build.main() == {"success": 0, "build_failure": 9, "wrong_proxy": 1}[outcome]
    assert {path: path.read_bytes() for path in originals} == originals


@pytest.mark.parametrize(
    "origin",
    [
        "version-mismatch",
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
    monkeypatch.delenv("EUROEVAL_VERSION", raising=False)

    if origin == "version-mismatch":
        monkeypatch.setenv("EUROEVAL_VERSION", "18.5.0")
        origin = "https://backend.example"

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

    monkeypatch.setattr(build.subprocess, "run", run)
    assert build.main() == 1
