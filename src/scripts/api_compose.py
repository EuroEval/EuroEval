"""Safely operate the EuroEval API Compose project."""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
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
    """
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
        private = _load_private_environment()
        if args.operation == "validate":
            command = ["config", "--quiet"]
        elif args.operation == "up":
            if args.target in ("all", "redis"):
                _ensure_volume_exclusive()
            command = ["up", "--detach", "--wait", "--wait-timeout", "90"]
            if args.target == "api":
                command.extend(("--no-deps", "api"))
            elif args.target != "all":
                command.append(args.target)
            if args.force_recreate:
                command.append("--force-recreate")
        elif args.operation == "status":
            command = ["ps"]
        else:
            command = ["stop", *([args.target] if args.target != "all" else [])]
        env = _compose_environment(runtime, private)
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
        if result.stdout.strip():
            print(result.stdout)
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


def _compose_environment(
    runtime: dict[str, object], private: dict[str, str]
) -> dict[str, str]:
    """Build the isolated Compose interpolation environment.

    Returns:
        The environment passed to Docker Compose.
    """
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(Path.home())}
    env.update({str(key): str(value) for key, value in runtime.items()})
    env.update(private)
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


def _load_private_environment() -> dict[str, str]:
    """Read the API's complete private environment from its running container.

    Returns:
        The existing API container environment.

    Raises:
        ValueError: If the container environment is unavailable or invalid.
    """
    result = subprocess.run(
        ["docker", "inspect", "euroeval-api-api-1"],
        capture_output=True,
        text=True,
        check=True,
    )
    try:
        env_items = json.loads(result.stdout)[0]["Config"]["Env"]
        environment = dict(item.split("=", 1) for item in env_items)
        if not environment.get("REDIS_URL"):
            raise ValueError
        return environment
    except (IndexError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        raise ValueError(
            "API container does not provide a valid private environment"
        ) from None


def _load_runtime() -> dict[str, object]:
    """Load the private JSON Compose override with restrictive permissions.

    Returns:
        The validated public runtime settings.

    Raises:
        ValueError: If the file is unsafe or malformed.
    """
    info = RUNTIME.stat()
    if (
        stat.S_IMODE(info.st_mode) != 0o600
        or info.st_uid != os.getuid()
        or not RUNTIME.is_file()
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
    return runtime


def _validate_runtime(runtime: dict[str, object]) -> None:
    """Validate immutable image IDs and narrowly trusted network configuration.

    Raises:
        ValueError: If image or network settings are invalid.
    """
    for key in ("API_IMAGE", "API_REDIS_IMAGE"):
        if not isinstance(runtime.get(key), str) or not __import__("re").fullmatch(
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
