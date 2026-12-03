"""Supervise local result collection and coordinate safe worker adoption."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Iterator


def main() -> None:
    """Serve the fixed inspect and adopt command-line interface."""
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("inspect", "adopt"):
        command = commands.add_parser(name)
        command.add_argument("--root", type=Path, required=True)
        if name == "inspect":
            command.add_argument("--instance")
        else:
            command.add_argument("--instance", required=True)
            command.add_argument("--owner", required=True)
            command.add_argument("--owner-pid", type=int, required=True)
    args = parser.parse_args()
    try:
        result = (
            inspect(args.root, args.instance)
            if args.command == "inspect"
            else adopt(args.root, args.instance, args.owner, args.owner_pid)
        )
        print(json.dumps(result))
    except RuntimeError as exc:
        parser.error(str(exc))


def adopt(root: Path, instance: str, owner: str, owner_pid: int) -> dict[str, object]:
    """Latch an exact live collection into local-only mode.

    Args:
        root: Repository root.
        instance: Exact pipeline instance.
        owner: Worker run identifier.
        owner_pid: Live worker process to bind to the adoption.

    Returns:
        The adopted pipeline receipt.

    Raises:
        RuntimeError: If the pipeline is missing, terminal, or already production-owned.
    """
    state_dir = root.resolve() / ".pi" / "euroeval-results"
    state_dir.mkdir(parents=True, exist_ok=True)
    with (state_dir / "state.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = state_dir / f"{instance}.json"
        if not path.exists():
            raise RuntimeError("collection instance not found")
        record = json.loads(path.read_text())
        if record.get("exited") or record.get("phase") == "production":
            raise RuntimeError("collection is terminal or production has started")
        try:
            os.kill(owner_pid, 0)
        except OSError as exc:
            raise RuntimeError("owner process is not live") from exc
        record.update(
            local_only=True,
            owner_run_id=owner,
            owner_pid=owner_pid,
            owner_start=process_start(owner_pid),
        )
        _save(path, record)
    return {"adopted": True, "pipeline": record}


def _save(path: Path, value: dict[str, object]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value))
    temporary.replace(path)


def process_start(pid: int) -> str:
    """Return a stable-enough process start identity for the current host."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1].split()[19]
    except (OSError, IndexError):
        try:
            return str(os.stat(f"/proc/{pid}").st_ctime_ns)
        except OSError:
            return "unknown"


def inspect(root: Path, instance: str | None = None) -> dict[str, object]:
    """Read runtime receipts, filtering to one exact instance when requested.

    Args:
        root: Repository root.
        instance: Optional exact runtime instance identifier.

    Returns:
        JSON-compatible pipeline records.
    """
    state_dir = root.resolve() / ".pi" / "euroeval-results"
    records = []
    if state_dir.exists():
        for path in state_dir.glob("*.json"):
            try:
                record = json.loads(path.read_text())
            except (OSError, ValueError):
                continue
            if instance is not None and record.get("instance_id") != instance:
                continue
            if instance is None and record.get("exited"):
                continue
            records.append(record)
    return {"pipelines": records}


def run(root: Path, args: list[str]) -> int:
    """Run the ordinary collector as its supervised Python child.

    Args:
        root: Repository root.
        args: Collector script and command-line arguments.

    Returns:
        The actual collector process exit status.
    """
    identity = uuid.uuid4().hex
    state_dir = root.resolve() / ".pi" / "euroeval-results"
    state_dir.mkdir(parents=True, exist_ok=True)
    path = state_dir / f"{identity}.json"
    record: dict[str, object] = {
        "instance_id": identity,
        "repo_root": str(root.resolve()),
        "pid": os.getpid(),
        "supervisor_pid": os.getpid(),
        "process_start": process_start(os.getpid()),
        "tty": os.ttyname(0) if os.isatty(0) else None,
        "pgid": os.getpgrp(),
        "phase": "starting",
        "local_only": False,
        "owner_run_id": None,
        "report": None,
        "exit_code": None,
        "exited": False,
        "consumed_manual_models": [],
    }
    _save(path, record)
    env = os.environ.copy()
    env["EUROEVAL_COLLECTION_RUNTIME_GUARD"] = "1"
    try:
        child = subprocess.Popen([sys.executable, *args], cwd=root, env=env)
        record.update(
            pid=child.pid,
            process_start=process_start(child.pid),
            phase="initial-preflight",
        )
        _save(path, record)
        code = child.wait()
    except KeyboardInterrupt:
        child.terminate()
        code = child.wait()
    record.update(
        exit_code=code, exited=True, phase="completed" if code == 0 else "failed"
    )
    _save(path, record)
    return code


def writer_lock(root: Path) -> contextlib.AbstractContextManager[None]:
    """Return the shared exclusive lock for result-file writers.

    Args:
        root: Repository root whose result records and staging are protected.

    Returns:
        A context manager held until its caller exits.
    """

    @contextlib.contextmanager
    def acquire() -> Iterator[None]:
        directory = root / ".pi" / "euroeval-results"
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "writer.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    return acquire()


if __name__ == "__main__":
    main()
