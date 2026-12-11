"""Public CLI checks for safe API Compose operations."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import api_compose


def test_api_recreation_keeps_redis_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recreate only the API using both files and the saved private environment.

    Args:
        tmp_path: Temporary configuration directory.
        monkeypatch: Isolated runtime and Docker adapters.
    """
    runtime = tmp_path / "runtime.json"
    runtime.write_text(
        json.dumps(
            {
                "x-runtime": {
                    "API_IMAGE": "sha256:" + "a" * 64,
                    "API_REDIS_IMAGE": "sha256:" + "b" * 64,
                    "API_EGRESS_SUBNET": "172.19.0.0/24",
                    "API_EGRESS_GATEWAY": "172.19.0.1",
                    "API_FORWARDED_ALLOW_IPS": "172.19.0.1",
                },
                "services": {
                    "api": {
                        "environment": {
                            "REDIS_URL": "redis://:password@euroeval-redis:6379",
                            "FORWARDED_ALLOW_IPS": "172.19.0.1",
                            "PRIVATE_KEY": "line1\nline2$$literal",
                        }
                    }
                },
            }
        )
    )
    runtime.chmod(0o600)
    monkeypatch.setattr(api_compose, "RUNTIME", runtime)
    monkeypatch.setattr(
        sys, "argv", ["api_compose.py", "up", "api", "--force-recreate"]
    )
    calls: list[list[str]] = []

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        """Model Docker's inspection and successful Compose startup contracts.

        Args:
            command: Requested Docker command.
            kwargs: Subprocess settings.

        Returns:
            The matching bounded Docker response.
        """
        calls.append(command)
        if command[1:3] == ["ps", "--format"]:
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
        if command[1] == "inspect":
            return subprocess.CompletedProcess(
                command, 0, stdout="healthy\n", stderr=""
            )
        assert kwargs["capture_output"] is True
        assert kwargs["env"].get("COMPOSE_FILE") is None
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    assert api_compose.main() == 0
    compose = calls[-1]
    assert "--no-deps" in compose
    assert "--force-recreate" in compose
    assert compose[compose.index("--env-file") + 1] == "/dev/null"
    assert str(runtime) in compose


@pytest.mark.parametrize(
    "failure", ["missing", "permissions", "gateway", "writer", "unhealthy"]
)
def test_unsafe_start_is_refused(
    failure: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refuse unsafe startup without executing Compose or exposing credentials.

    Args:
        failure: Unsafe precondition to exercise.
        tmp_path: Temporary configuration directory.
        monkeypatch: Isolated runtime and Docker adapters.
    """
    runtime = tmp_path / "runtime.json"
    runtime.write_text(
        json.dumps(
            {
                "x-runtime": {
                    "API_IMAGE": "sha256:" + "a" * 64,
                    "API_REDIS_IMAGE": "sha256:" + "b" * 64,
                    "API_EGRESS_SUBNET": "172.19.0.0/24",
                    "API_EGRESS_GATEWAY": "172.19.0.1",
                    "API_FORWARDED_ALLOW_IPS": "*"
                    if failure == "gateway"
                    else "172.19.0.1",
                },
                "services": {
                    "api": {
                        "environment": {
                            "REDIS_URL": "redis://:password@euroeval-redis:6379",
                            "FORWARDED_ALLOW_IPS": "*"
                            if failure == "gateway"
                            else "172.19.0.1",
                        }
                    }
                },
            }
        )
    )
    runtime.chmod(0o644 if failure == "permissions" else 0o600)
    if failure == "missing":
        runtime.unlink()
    monkeypatch.setattr(api_compose, "RUNTIME", runtime)
    monkeypatch.setattr(sys, "argv", ["api_compose.py", "up", "api"])

    def run(command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        """Model unhealthy Redis or a competing Compose-managed volume writer.

        Args:
            command: Requested Docker command.
            kwargs: Subprocess settings.

        Returns:
            Inspection evidence for the selected failure.
        """
        assert command[1] != "compose"
        if command[1] == "ps":
            output = "other\n" if failure == "writer" else ""
        elif "--format" in command:
            output = "unhealthy\n"
        else:
            output = json.dumps(
                [
                    {
                        "Name": "/other-redis-1",
                        "Config": {
                            "Labels": {
                                "com.docker.compose.project": "other",
                                "com.docker.compose.service": "redis",
                            }
                        },
                        "Mounts": [{"Name": "euroeval-redis-data", "RW": True}],
                    }
                ]
            )
        return subprocess.CompletedProcess(command, 0, stdout=output, stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    assert api_compose.main() == 2
