"""Safely operate the EuroEval API Compose project."""

from __future__ import annotations

import argparse
import json
import os
import re
import stat
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = Path.home() / ".config/euroeval/api-compose/runtime.compose.json"


def main() -> int:
    """Validate runtime inputs and run a fixed Compose operation."""
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("validate", "up", "status", "stop"))
    parser.add_argument(
        "target", nargs="?", choices=("redis", "api", "all"), default="all"
    )
    parser.add_argument("--force-recreate", action="store_true")
    args = parser.parse_args()
    try:
        runtime = _load_runtime()
        _validate_runtime(runtime)
        if args.operation == "validate":
            command = ["config", "--quiet"]
        elif args.operation == "up":
            command = ["up", "--detach", "--wait"]
            if args.target != "all":
                command.append(args.target)
            if args.force_recreate:
                command.append("--force-recreate")
            if args.target in ("redis", "all"):
                _ensure_volume_exclusive()
        elif args.operation == "status":
            command = ["ps"]
        else:
            command = ["stop", *([args.target] if args.target != "all" else [])]
        env = _compose_environment(runtime)
        result = subprocess.run(
            [
                "docker",
                "compose",
                "--project-name",
                "euroeval-api",
                "--env-file",
                "/dev/null",
                "-f",
                str(ROOT / "compose.api.yaml"),
                "-f",
                str(RUNTIME),
                *command,
            ],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode:
            print(
                "Compose operation failed; output suppressed to protect credentials.",
                file=sys.stderr,
            )
            return result.returncode
        if args.operation == "status":
            print(_sanitise(result.stdout))
        elif result.stdout.strip():
            print(_sanitise(result.stdout))
        return 0
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"API Compose refused: {error}", file=sys.stderr)
        return 2


def _compose_environment(runtime: dict[str, object]) -> dict[str, str]:
    """Provide only required runtime interpolation, never ambient environment."""
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(Path.home())}
    env.update({str(key): str(value) for key, value in runtime.items()})
    env["COMPOSE_PROJECT_NAME"] = "euroeval-api"
    return env


def _ensure_volume_exclusive() -> None:
    """Refuse Redis start if another running container mounts its data volume."""
    result = subprocess.run(
        ["docker", "ps", "--format", "{{.ID}}"],
        capture_output=True,
        text=True,
        check=True,
    )
    for container_id in result.stdout.splitlines():
        inspect = subprocess.run(
            [
                "docker",
                "inspect",
                "--format",
                '{{if index .Config.Labels "com.docker.compose.project"}}managed{{end}} {{range .Mounts}}{{if eq .Name "euroeval-redis-data"}}volume{{end}}{{end}}',
                container_id,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        details = inspect.stdout.strip().split()
        if "volume" in details and "managed" not in details:
            raise ValueError("Redis data volume is mounted by a running container")


def _load_runtime() -> dict[str, object]:
    """Load a private JSON Compose override with restrictive permissions."""
    info = RUNTIME.stat()
    if stat.S_IMODE(info.st_mode) != 0o600 or info.st_uid != os.getuid():
        raise ValueError("runtime override must be owned by this user and mode 0600")
    document = json.loads(RUNTIME.read_text())
    if not isinstance(document, dict) or not isinstance(
        document.get("x-runtime"), dict
    ):
        raise ValueError("runtime override must contain an x-runtime object")
    return document["x-runtime"]


def _sanitise(output: str) -> str:
    """Redact secret-bearing URL values before displaying Compose output."""
    return re.sub(r"(redis://[^:@/]+:)[^@/]+(@)", r"\1[REDACTED]\2", output)


def _validate_runtime(runtime: dict[str, object]) -> None:
    """Reject incomplete or unsafe immutable image and network settings."""
    required = (
        "API_IMAGE",
        "API_REDIS_IMAGE",
        "API_REDIS_URL",
        "API_REDIS_PASSWORD",
        "API_FORWARDED_ALLOW_IPS",
        "API_EGRESS_SUBNET",
        "API_EGRESS_GATEWAY",
    )
    if any(
        not isinstance(runtime.get(key), str) or not runtime[key] for key in required
    ):
        raise ValueError("runtime override lacks required string values")
    for key in ("API_IMAGE", "API_REDIS_IMAGE"):
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", str(runtime[key])):
            raise ValueError(f"{key} must be an immutable sha256 image ID")
    if runtime["API_REDIS_PASSWORD"] not in str(runtime["API_REDIS_URL"]):
        raise ValueError("Redis URL must include the configured Redis password")
    if runtime["API_FORWARDED_ALLOW_IPS"] == "*":
        raise ValueError("wildcard forwarded-IP trust is forbidden")
    if not str(runtime["API_EGRESS_GATEWAY"]).startswith("172."):
        raise ValueError("egress gateway must use the preflighted private subnet")


if __name__ == "__main__":
    raise SystemExit(main())
