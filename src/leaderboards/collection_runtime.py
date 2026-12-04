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
import time
import uuid
from pathlib import Path
from typing import Iterator

_INSTANCE_ENV = "EUROEVAL_COLLECTION_RUNTIME_INSTANCE"
_OWNER_PATTERN = re.compile(r"[A-Za-z0-9._-]{1,100}")
_ID_PATTERN = re.compile(r"[0-9a-f]{32}")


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
    except (RuntimeError, OSError, ValueError) as exc:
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
        RuntimeError: If receipt or process binding is invalid.
    """
    root = root.resolve(strict=True)
    if not _valid_id(instance) or not _OWNER_PATTERN.fullmatch(owner):
        raise RuntimeError("invalid collection or owner identifier")
    state_dir = _state_dir(root)
    with _locked(_lock_path(root)):
        path = state_dir / f"{instance}.json"
        record = _read_record(path, instance, root)
        if record.get("exited") or record.get("phase") == "production":
            raise RuntimeError("collection is terminal or production has started")
        if not _live(owner_pid, process_start(owner_pid)):
            raise RuntimeError("owner process is not live")
        if not _live(
            int(str(record["pid"])), str(record["process_start"])
        ) or not _live(
            int(str(record["supervisor_pid"])), str(record["supervisor_start"])
        ):
            raise RuntimeError("collection process identity changed")
        if record.get("local_only") and record.get("owner_run_id") != owner:
            old_pid_value = record.get("owner_pid")
            old_pid = old_pid_value if isinstance(old_pid_value, int) else 0
            if _live(old_pid, str(record.get("owner_start") or "")):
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
    """Check a process identity.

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
    """Run the collector as a child with a private, atomically updated receipt.

    Args:
        root: Repository root.
        args: Collector script and command-line arguments.

    Returns:
        The actual collector process exit status.
    """
    root = root.resolve(strict=True)
    state_dir = _state_dir(root)
    identity = uuid.uuid4().hex
    path = state_dir / f"{identity}.json"
    start = process_start(os.getpid())
    record: dict[str, object] = {
        "protocol_version": 1,
        "instance_id": identity,
        "repo_root": str(root),
        "pid": 0,
        "supervisor_pid": os.getpid(),
        "supervisor_start": start,
        "process_start": "",
        "tty": os.ttyname(0) if os.isatty(0) else None,
        "pgid": os.getpgrp(),
        "phase": "starting",
        "local_only": os.environ.get("EUROEVAL_RESULTS_LOCAL_REVIEW", "").lower()
        in {"1", "true", "yes"}
        or "--local-review" in args,
        "owner_run_id": None,
        "owner_pid": None,
        "owner_start": None,
        "report": None,
        "exit_code": None,
        "exited": False,
        "consumed_manual_models": [],
    }
    _save(path, record)
    env = os.environ.copy()
    env[_INSTANCE_ENV] = identity
    env["EUROEVAL_COLLECTION_RUNTIME_ROOT"] = str(root)
    env["EUROEVAL_COLLECTION_RUNTIME_GUARD"] = "1"
    child = subprocess.Popen([sys.executable, *args], cwd=root, env=env)
    record.update(
        pid=child.pid, process_start=process_start(child.pid), phase="initial-preflight"
    )
    _save(path, record)
    try:
        code = child.wait()
    except KeyboardInterrupt:
        # The terminal already delivered SIGINT to the entire foreground job.
        code = child.wait()
    with _locked(_lock_path(root)):
        record = _read_record(path, identity, root)
        record.update(
            exit_code=code, exited=True, phase="completed" if code == 0 else "failed"
        )
        _save(path, record)
    return code


def _lock_path(root: Path) -> Path:
    """Return the shared state lock outside collector receipts.

    Raises:
        RuntimeError: If the state directory is a symbolic link.
    """
    directory = root / ".pi" / "euroeval-results"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if directory.is_symlink():
        raise RuntimeError("runtime state directory must not be a symlink")
    return directory / "state.lock"


@contextlib.contextmanager
def _locked(path: Path, blocking: bool = True) -> Iterator[None]:
    """Serialise short receipt updates or refuse overlapping result writers.

    Args:
        path: The dedicated state or writer lock file.
        blocking: Wait for short state updates, but not long-running writers.

    Raises:
        RuntimeError: If the lock is unsafe or busy.
    """
    if path.is_symlink():
        raise RuntimeError("collection state lock must not be a symlink")
    descriptor = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        os.fchmod(descriptor, 0o600)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError as exc:
            raise RuntimeError("collection state is busy") from exc
        yield
    finally:
        os.close(descriptor)


def _read_record(path: Path, identity: str, root: Path) -> dict[str, object]:
    """Read and validate a root-bound runtime receipt.

    Returns:
        The validated receipt.

    Raises:
        RuntimeError: If receipt identity or root validation fails.
    """
    if path.is_symlink() or not path.is_file():
        raise RuntimeError("collection instance not found")
    record = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(record, dict)
        or record.get("protocol_version") != 1
        or record.get("instance_id") != identity
        or record.get("repo_root") != str(root)
    ):
        raise RuntimeError("invalid collection receipt")
    return record


def _save(path: Path, value: dict[str, object]) -> None:
    """Atomically replace a receipt without following a temporary symlink.

    Raises:
        RuntimeError: If the temporary path is a symbolic link.
    """
    temporary = path.with_suffix(".tmp")
    if temporary.is_symlink():
        raise RuntimeError("runtime temporary file must not be a symlink")
    descriptor = os.open(
        temporary, os.O_CREAT | os.O_TRUNC | os.O_WRONLY | os.O_NOFOLLOW, 0o600
    )
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _state_dir(root: Path) -> Path:
    """Create the private collector receipt directory.

    Returns:
        The private collector receipt directory.

    Raises:
        RuntimeError: If a runtime directory is a symbolic link.
    """
    pi = root / ".pi"
    if pi.is_symlink():
        raise RuntimeError("runtime parent must not be a symlink")
    pi.mkdir(mode=0o700, exist_ok=True)
    _lock_path(root)
    directory = pi / "euroeval-results" / "collectors"
    if directory.is_symlink():
        raise RuntimeError("runtime directory must not be a symlink")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory.chmod(0o700)
    return directory


def _valid_id(value: str) -> bool:
    """Return whether an instance identifier is 32 hexadecimal characters."""
    return bool(_ID_PATTERN.fullmatch(value))


def inspect(root: Path, instance: str | None = None) -> dict[str, object]:
    """Read runtime receipts, filtering to one exact instance when requested.

    Args:
        root: Repository root.
        instance: Optional exact runtime instance identifier.

    Returns:
        JSON-compatible pipeline records.

    Raises:
        RuntimeError: If the requested instance identifier is invalid.
    """
    root = root.resolve(strict=True)
    if instance is not None and not _valid_id(instance):
        raise RuntimeError("invalid collection identifier")
    state_dir = _state_dir(root)
    paths = [state_dir / f"{instance}.json"] if instance else state_dir.iterdir()
    records = []
    for path in paths:
        if path.name.endswith(".json") and _valid_id(path.stem):
            try:
                record = _read_record(path, path.stem, root)
            except (OSError, ValueError, RuntimeError):
                continue
            record["live"] = _live(
                int(str(record.get("pid", 0))), str(record.get("process_start", ""))
            ) and _live(
                int(str(record.get("supervisor_pid", 0))),
                str(record.get("supervisor_start", "")),
            )
            if instance is not None or (
                not record.get("exited")
                and _live(
                    int(str(record.get("pid", 0))), str(record.get("process_start", ""))
                )
                and _live(
                    int(str(record.get("supervisor_pid", 0))),
                    str(record.get("supervisor_start", "")),
                )
            ):
                records.append(record)
    return {"pipelines": records}


class CollectionRuntime:
    """Bound interface for atomically updating a supervised collection receipt."""

    def __init__(self, root: Path, instance: str) -> None:
        """Create a runtime bound to an existing instance.

        Args:
            root: Repository root.
            instance: Exact runtime instance identifier.

        Raises:
            RuntimeError: If the instance identifier is unsafe.
        """
        if not _valid_id(instance):
            raise RuntimeError("invalid collection identifier")
        self.root = root.resolve(strict=True)
        self.instance = instance
        self.directory = _state_dir(self.root)
        self.path = self.directory / f"{instance}.json"

    def enter_production(self) -> bool:
        """Latch production unless adoption has made this collection local-only.

        Returns:
            Whether production was entered.
        """
        with _locked(_lock_path(self.root)):
            record = _read_record(self.path, self.instance, self.root)
            if record.get("local_only"):
                return False
            record["phase"] = "production"
            _save(self.path, record)
            return True

    @classmethod
    def from_environment(cls, root: Path) -> CollectionRuntime | None:
        """Bind to the validated receipt named by the worker environment.

        Args:
            root: Repository root expected for the collection.

        Returns:
            A bound runtime, or None for an ordinary unsupervised process.

        Raises:
            RuntimeError: If the runtime environment is invalid or stale.
        """
        instance = os.environ.get(_INSTANCE_ENV)
        if not instance:
            return None
        if not _valid_id(instance):
            raise RuntimeError("invalid runtime environment identifier")
        canonical = root.resolve(strict=True)
        directory = _state_dir(canonical)
        deadline = time.monotonic() + 10
        while True:
            try:
                record = _read_record(
                    directory / f"{instance}.json", instance, canonical
                )
                supervisor_value = record.get("supervisor_pid")
                if not isinstance(supervisor_value, int):
                    return None
                supervisor = supervisor_value
                supervisor_start = str(record.get("supervisor_start", ""))
                if (
                    record.get("repo_root") == str(canonical)
                    and supervisor == os.getppid()
                    and _live(supervisor, supervisor_start)
                    and record.get("pid") == os.getpid()
                    and record.get("process_start") == process_start(os.getpid())
                ):
                    return cls(canonical, instance)
            except (OSError, ValueError, RuntimeError):
                pass
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    "collection runtime environment is not bound to this process"
                )
            time.sleep(0.02)

    @property
    def local_only(self) -> bool:
        """The freshly read local-only latch value."""
        with _locked(_lock_path(self.root)):
            return bool(
                _read_record(self.path, self.instance, self.root).get("local_only")
            )

    def phase(self, value: str) -> None:
        """Merge a worker phase into the current receipt under the state lock.

        Args:
            value: New phase label.
        """
        self._merge({"phase": value})

    def _merge(self, changes: dict[str, object]) -> None:
        """Merge changes into a fresh record while holding the shared lock."""
        with _locked(_lock_path(self.root)):
            record = _read_record(self.path, self.instance, self.root)
            record.update(changes)
            _save(self.path, record)

    def record_manual_models(self, models: list[str]) -> None:
        """Record model identifiers consumed by manual review.

        Args:
            models: Model identifiers consumed by the worker.
        """
        self._merge({"consumed_manual_models": models})

    def update_report(self, report: dict[str, object]) -> None:
        """Store the worker's latest collection report.

        Args:
            report: JSON-compatible report mapping.
        """
        self._merge({"report": report})


def _process_tty(pid: int) -> str | None:
    """Return a process's controlling terminal path when available."""
    result = subprocess.run(
        ["ps", "-p", str(pid), "-o", "tty="],
        capture_output=True,
        text=True,
        check=False,
    )
    tty = result.stdout.strip()
    return f"/dev/{tty}" if result.returncode == 0 and tty and tty != "??" else None


def writer_lock(root: Path) -> contextlib.AbstractContextManager[None]:
    """Return the shared exclusive lock for result-file writers.

    Args:
        root: Repository root whose result records and staging are protected.

    Returns:
        A context manager held until its caller exits.
    """

    @contextlib.contextmanager
    def acquire() -> Iterator[None]:
        """Hold the dedicated writer lock, never the runtime-state lock."""
        path = _lock_path(root).with_name("writer.lock")
        with _locked(path=path, blocking=False):
            yield

    return acquire()


if __name__ == "__main__":
    main()
