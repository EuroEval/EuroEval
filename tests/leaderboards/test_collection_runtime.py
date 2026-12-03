"""Public-interface regression tests for supervised collection runtime behaviour."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import textwrap
import threading
import uuid
from pathlib import Path

import pytest

from leaderboards.collection_runtime import adopt, inspect, writer_lock

_CHILD = textwrap.dedent(
    """
    import sys
    from pathlib import Path
    from leaderboards.collection_runtime import CollectionRuntime

    root = Path(sys.argv[1])
    runtime = CollectionRuntime.from_environment(root)
    if runtime is None:
        raise SystemExit(90)
    runtime.phase("collecting")
    print("READY", flush=True)
    sys.stdin.readline()
    if len(sys.argv) > 3 and sys.argv[3] == "production-first":
        entered = runtime.enter_production()
        print("PRODUCTION" if entered else "LOCAL", flush=True)
        sys.stdin.readline()
    elif runtime.enter_production():
        Path(root, "production-marker").write_text("entered")
    runtime.update_report({"status": "completed", "summary": "fixture"})
    raise SystemExit(int(sys.argv[2]))
    """
)


_SUPERVISOR = textwrap.dedent(
    """
    import sys
    from pathlib import Path
    from leaderboards.collection_runtime import run

    args = ["-c", sys.argv[2], sys.argv[1], sys.argv[3]]
    raise SystemExit(run(Path(sys.argv[1]), args))
    """
)


def test_adoption_latches_local_only_for_owner_process(tmp_path: Path) -> None:
    """Adoption blocks production while retaining a completed report."""
    root = tmp_path / "repo"
    process = start_collection(root=root, exit_code=0)
    try:
        records = inspect(root=root)["pipelines"]
        assert isinstance(records, list) and len(records) == 1
        first_record = records[0]
        assert isinstance(first_record, dict)
        instance = str(first_record["instance_id"])
        result = adopt(
            root=root,
            instance=instance,
            owner=f"test-{uuid.uuid4().hex}",
            owner_pid=os.getpid(),
        )
        assert result["adopted"] is True
        assert finish_collection(process) == 0
        records = inspect(root=root, instance=instance)["pipelines"]
        assert isinstance(records, list) and records
        record = records[0]
        assert isinstance(record, dict)
        assert record["local_only"] is True
        assert record["exit_code"] == 0
        assert record["report"] == {"status": "completed", "summary": "fixture"}
        assert not (root / "production-marker").exists()
    finally:
        stop_collection(process)


def finish_collection(process: subprocess.Popen[str]) -> int:
    """Release the fixture worker and return its actual supervisor status.

    Args:
        process: Supervisor launched by this test fixture.

    Returns:
        The status returned by the public runtime supervisor.
    """
    assert process.stdin is not None
    process.stdin.write("finish\n")
    process.stdin.flush()
    return process.wait(timeout=10)


def start_collection(root: Path, exit_code: int) -> subprocess.Popen[str]:
    """Start a fixture-owned collection and wait until its worker is ready.

    Args:
        root: Isolated repository root for the collection.
        exit_code: Exit status requested of the fixture worker.

    Returns:
        The live supervisor process.

    """
    root.mkdir()
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            _SUPERVISOR,
            str(root),
            _CHILD,
            str(exit_code),
            "production-first" if exit_code == -1 else "",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        assert process.stdout is not None
        assert process.stdout.readline().strip() == "READY"
    except BaseException:
        stop_collection(process)
        raise
    return process


def stop_collection(process: subprocess.Popen[str]) -> None:
    """Stop a fixture-owned process group if it has not already exited.

    Args:
        process: Supervisor launched by this test fixture.
    """
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def test_production_prevents_later_adoption(tmp_path: Path) -> None:
    """A live collection that entered production cannot subsequently be adopted."""
    root = tmp_path / "repo"
    process = start_collection(root=root, exit_code=-1)
    try:
        records = inspect(root=root)["pipelines"]
        assert isinstance(records, list) and records
        first_record = records[0]
        assert isinstance(first_record, dict)
        instance = str(first_record["instance_id"])
        assert process.stdin is not None
        assert process.stdout is not None
        process.stdin.write("produce\n")
        process.stdin.flush()
        assert process.stdout.readline().strip() == "PRODUCTION"
        with pytest.raises(RuntimeError):
            adopt(
                root=root,
                instance=instance,
                owner=f"test-{uuid.uuid4().hex}",
                owner_pid=os.getpid(),
            )
        process.stdin.write("finish\n")
        process.stdin.flush()
        assert process.wait(timeout=10) == 255
    finally:
        stop_collection(process)


def test_report_does_not_mask_actual_child_failure(tmp_path: Path) -> None:
    """A completed report cannot turn a nonzero worker exit into success."""
    root = tmp_path / "repo"
    process = start_collection(root=root, exit_code=7)
    try:
        records = inspect(root=root)["pipelines"]
        assert isinstance(records, list) and records
        first_record = records[0]
        assert isinstance(first_record, dict)
        instance = str(first_record["instance_id"])
        assert finish_collection(process) == 7
        records = inspect(root=root, instance=instance)["pipelines"]
        assert isinstance(records, list) and records
        record = records[0]
        assert isinstance(record, dict)
        assert record["exit_code"] == 7
        assert record["report"] == {"status": "completed", "summary": "fixture"}
    finally:
        stop_collection(process)


def test_writer_lock_serialises_overlapping_writers(tmp_path: Path) -> None:
    """An overlapping writer waits until the held lock is released."""
    root = tmp_path / "repo"
    root.mkdir()
    acquired = threading.Event()

    def acquire_after_release() -> None:
        with writer_lock(root=root):
            acquired.set()

    with writer_lock(root=root):
        waiter = threading.Thread(target=acquire_after_release)
        waiter.start()
        assert not acquired.wait(timeout=0.1)
    waiter.join(timeout=5)
    assert acquired.is_set()
    assert not waiter.is_alive()
