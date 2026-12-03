"""Supervise local result collection and coordinate safe worker adoption."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import re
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
    root = root.resolve(strict=True)
    if not _valid_id(instance) or not _valid_id(owner):
        raise RuntimeError("invalid collection or owner identifier")
    state_dir = _state_dir(root)
    with _locked(state_dir / "state.lock"):
        path = state_dir / f"{instance}.json"
        record = _read_record(path, instance, root)
        if record.get("exited") or record.get("phase") == "production":
            raise RuntimeError("collection is terminal or production has started")
        if not _live(owner_pid, process_start(owner_pid)):
            raise RuntimeError("owner process is not live")
        if record.get("local_only") and record.get("owner_run_id") != owner:
            raise RuntimeError("collection is already adopted")
        record.update(
            local_only=True,
            owner_run_id=owner,
            owner_pid=owner_pid,
            owner_start=process_start(owner_pid),
        )
        _save(path, record)
    return {"adopted": True, "pipeline": record}


def _live(pid: int, start: str) -> bool:
    """Check a process is live and still has its recorded start identity.

    Args:
        pid: Process identifier.
        start: Recorded process start identity.

    Returns:
        Whether the process identity still matches.
    """
    if pid <= 0 or not start:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return process_start(pid) == start


def process_start(pid: int) -> str:
    """Return a stable-enough process start identity for the current host."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1].split()
        return fields[19]
    except (OSError, IndexError):
        result = subprocess.run(
            ["ps", "-p", str(pid), "-o", "lstart="],
            capture_output=True,
            text=True,
            check=False,
        )
        start = result.stdout.strip()
        return start if result.returncode == 0 and start else ""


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


def _save(path: Path, value: dict[str, object]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value))
    temporary.replace(path)


@contextlib.contextmanager
def _locked(path: Path) -> Iterator[None]:
    """Acquire the state lock without waiting indefinitely.

    Args:
        path: Lock file path.

    Raises:
        RuntimeError: If another operation holds the lock.
    """
    descriptor = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        os.fchmod(descriptor, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("collection state is busy") from exc
        with os.fdopen(os.dup(descriptor), "r"):
            yield
    finally:
        os.close(descriptor)


def _read_record(path: Path, identity: str, root: Path) -> dict[str, object]:
    """Read only a registered, root-bound runtime receipt.

    Args:
        path: Receipt path.
        identity: Expected collection identifier.
        root: Expected repository root.

    Returns:
        The validated runtime receipt.

    Raises:
        RuntimeError: If the receipt is not registered for this root.
    """
    if path.is_symlink() or not path.is_file():
        raise RuntimeError("collection instance not found")
    record = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(record, dict)
        or record.get("instance_id") != identity
        or record.get("repo_root") != str(root)
    ):
        raise RuntimeError("invalid collection receipt")
    return record


def _state_dir(root: Path) -> Path:
    """Create and validate the private runtime directory.

    Args:
        root: Repository root.

    Returns:
        The private runtime state directory.

    Raises:
        RuntimeError: If the directory is a symbolic link.
    """
    directory = root / ".pi" / "euroeval-results"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory.chmod(0o700)
    if directory.is_symlink():
        raise RuntimeError("runtime directory must not be a symlink")
    return directory


def _valid_id(value: str) -> bool:
    """Return whether an identifier is a canonical hexadecimal UUID."""
    return bool(re.fullmatch(r"[0-9a-f]{32}", value))


def inspect(root: Path, instance: str | None = None) -> dict[str, object]:
    """Read runtime receipts, filtering to one exact instance when requested.

    Args:
        root: Repository root.
        instance: Optional exact runtime instance identifier.

    Returns:
        JSON-compatible pipeline records.

    Raises:
        RuntimeError: If the instance identifier is invalid.
    """
    root = root.resolve(strict=True)
    if instance is not None and not _valid_id(instance):
        raise RuntimeError("invalid collection identifier")
    state_dir = _state_dir(root)
    records = []
    if state_dir.exists():
        paths = [state_dir / f"{instance}.json"] if instance else state_dir.iterdir()
        for path in paths:
            if path.name.endswith(".json") and _valid_id(path.stem):
                try:
                    record = _read_record(path, path.stem, root)
                except (OSError, ValueError, RuntimeError):
                    continue
                if instance is None and record.get("exited"):
                    continue
                records.append(record)
    return {"pipelines": records}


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
