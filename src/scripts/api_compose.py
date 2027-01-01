"""Safely operate the EuroEval API Compose project."""

from __future__ import annotations

import argparse
import ipaddress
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
    """Validate private runtime settings and run a fixed Compose operation.

    Returns:
        The Compose exit status, or 2 when preflight refuses the operation.

    Raises:
        ValueError: Internally refused preconditions, converted to exit status 2.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("validate", "up", "status", "stop"))
    parser.add_argument(
        "target", nargs="?", choices=("redis", "api", "website", "all"), default="all"
    )
    parser.add_argument("--force-recreate", action="store_true")
    args = parser.parse_args()
    try:
        runtime = _load_runtime()
        _validate_runtime(runtime)
        if args.operation == "validate":
            command = ["config", "--quiet"]
        elif args.operation == "up":
            _ensure_volume_exclusive()
            command = ["up", "--detach", "--wait", "--wait-timeout", "90"]
            if args.target == "api":
                health = subprocess.run(
                    [
                        "docker",
                        "inspect",
                        "--format",
                        "{{.State.Health.Status}}",
                        "euroeval-api-redis-1",
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                if health.stdout.strip() != "healthy":
                    raise ValueError("Compose Redis must already be healthy")
                command.extend(("--no-deps", "api"))
            elif args.target == "website":
                command.extend(("--no-deps", "website"))
            elif args.target != "all":
                command.append(args.target)
            if args.force_recreate:
                command.append("--force-recreate")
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
                *(
                    ["--profile", "website"]
                    if args.operation in {"status", "validate"}
                    or args.target == "website"
                    else []
                ),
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
            print(result.stdout)
        else:
            print("Compose operation succeeded.")
        return 0
    except (
        OSError,
        ValueError,
        TypeError,
        json.JSONDecodeError,
        subprocess.SubprocessError,
    ):
        print(
            "API Compose refused: invalid runtime configuration or Docker operation.",
            file=sys.stderr,
        )
        return 2


def _compose_environment(runtime: dict[str, object]) -> dict[str, str]:
    """Build the isolated Compose interpolation environment.

    Returns:
        The environment passed to Docker Compose.
    """
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(Path.home())}
    env.update({str(key): str(value) for key, value in runtime.items()})
    env["COMPOSE_PROJECT_NAME"] = "euroeval-api"
    return env


def _ensure_volume_exclusive() -> None:
    """Reject every writer except the canonical project Redis container.

    Raises:
        ValueError: If inspection is unsafe or another container writes the volume.
    """
    result = subprocess.run(
        ["docker", "ps", "--format", "{{.ID}}"],
        capture_output=True,
        text=True,
        check=True,
    )
    for container_id in result.stdout.splitlines():
        inspect = subprocess.run(
            ["docker", "inspect", container_id],
            capture_output=True,
            text=True,
            check=True,
        )
        try:
            containers = json.loads(inspect.stdout)
            item = containers[0]
            mounts = item.get("Mounts", [])
            writer = any(
                mount.get("Name") == "euroeval-redis-data" and mount.get("RW")
                for mount in mounts
            )
            labels = item.get("Config", {}).get("Labels") or {}
            canonical = (
                labels.get("com.docker.compose.project") == "euroeval-api"
                and labels.get("com.docker.compose.service") == "redis"
                and item.get("Name", "").lstrip("/") == "euroeval-api-redis-1"
            )
        except (IndexError, KeyError, TypeError, json.JSONDecodeError):
            raise ValueError("could not safely inspect running containers") from None
        if writer and not canonical:
            raise ValueError("Redis data volume has an unrelated running writer")


def _load_runtime() -> dict[str, object]:
    """Load the private JSON Compose override with restrictive permissions.

    Returns:
        The validated public runtime settings.

    Raises:
        ValueError: If the file is unsafe or malformed.
    """
    info = RUNTIME.lstat()
    if (
        stat.S_IMODE(info.st_mode) != 0o600
        or info.st_uid != os.getuid()
        or not stat.S_ISREG(info.st_mode)
    ):
        raise ValueError(
            "runtime override must be a regular file owned by this user and mode 0600"
        )
    try:
        document = json.loads(RUNTIME.read_text())
    except (OSError, json.JSONDecodeError):
        raise ValueError("runtime override is unreadable or malformed") from None
    runtime = document.get("x-runtime") if isinstance(document, dict) else None
    if not isinstance(runtime, dict) or set(runtime) != {
        "API_IMAGE",
        "API_REDIS_IMAGE",
        "API_EGRESS_SUBNET",
        "API_EGRESS_GATEWAY",
        "API_FORWARDED_ALLOW_IPS",
    }:
        raise ValueError("runtime override must contain only public x-runtime settings")
    try:
        environment = document["services"]["api"]["environment"]
        if not isinstance(environment, dict) or not environment.get("REDIS_URL"):
            raise ValueError("private API environment is missing")
        if any(not isinstance(value, str) for value in environment.values()):
            raise ValueError("private API environment must contain strings")
        if environment.get("FORWARDED_ALLOW_IPS") != runtime["API_FORWARDED_ALLOW_IPS"]:
            raise ValueError("private forwarded trust must equal the gateway")
    except (KeyError, TypeError):
        raise ValueError("private API environment is missing") from None
    return runtime


def _validate_runtime(runtime: dict[str, object]) -> None:
    """Validate immutable image IDs and narrowly trusted network configuration.

    Raises:
        ValueError: If image or network settings are invalid.
    """
    for key in ("API_IMAGE", "API_REDIS_IMAGE"):
        if not isinstance(runtime.get(key), str) or not re.fullmatch(
            r"sha256:[0-9a-f]{64}", runtime[key]
        ):
            raise ValueError("runtime image IDs must be immutable sha256 digests")
    try:
        network = ipaddress.ip_network(str(runtime["API_EGRESS_SUBNET"]), strict=True)
        gateway = ipaddress.ip_address(str(runtime["API_EGRESS_GATEWAY"]))
        trusted = ipaddress.ip_address(str(runtime["API_FORWARDED_ALLOW_IPS"]))
    except (KeyError, ValueError, TypeError):
        raise ValueError("network settings must be valid IPv4 addresses") from None
    if (
        network.version != 4
        or gateway not in network
        or gateway == network.network_address
        or gateway == network.broadcast_address
        or trusted != gateway
    ):
        raise ValueError(
            "gateway and forwarded-IP trust must equal a usable subnet gateway"
        )


if __name__ == "__main__":
    raise SystemExit(main())
