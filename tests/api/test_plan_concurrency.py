"""Concurrent public lease updates preserve immutable runtime plans."""

from __future__ import annotations

import asyncio
import typing as t

import pytest
from redis.asyncio import Redis

from euroeval_api.leases import Lease
from euroeval_api.state import lease_key, save_lease
from tests.api.test_runtime_plan import LATVIAN, OTHER, RuntimeWorker
from tests.api.test_runtime_plan import runtime_worker as runtime_worker


@pytest.mark.anyio
async def test_heartbeat_cannot_erase_concurrently_registered_plan(
    runtime_worker: RuntimeWorker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A heartbeat started before registration must renew the authoritative lease.

    Args:
        runtime_worker: Signed public worker workflow using real Redis.
        monkeypatch: Pause one official Redis read after taking its snapshot.
    """
    snapshot_read = asyncio.Event()
    resume_read = asyncio.Event()
    original_get = Redis.get
    heartbeat_task: asyncio.Task | None = None

    async def delayed_get(client: Redis, name: str) -> object:
        """Pause only the heartbeat's first lease read, retaining real Redis results.

        Args:
            client: Official Redis client.
            name: Requested key.

        Returns:
            The exact result read before the controlled scheduling pause.
        """
        value = await original_get(client, name)
        if (
            asyncio.current_task() is heartbeat_task
            and name == lease_key(lease_id=runtime_worker.lease["lease_id"])
            and not snapshot_read.is_set()
        ):
            snapshot_read.set()
            await resume_read.wait()
        return value

    monkeypatch.setattr(Redis, "get", delayed_get)
    heartbeat_task = asyncio.create_task(runtime_worker.post("heartbeat"))
    try:
        await asyncio.wait_for(snapshot_read.wait(), timeout=5)
        registered = await runtime_worker.post(
            "plan", applicable_identity_suffixes=[LATVIAN]
        )
        assert registered.status_code == 200, registered.text
    finally:
        resume_read.set()
    renewed = await asyncio.wait_for(heartbeat_task, timeout=5)
    assert renewed.status_code == 200, renewed.text
    changed = await runtime_worker.post("plan", applicable_identity_suffixes=[OTHER])
    assert changed.status_code == 409, changed.text
    unchanged = await runtime_worker.post(
        "plan", applicable_identity_suffixes=[LATVIAN]
    )
    assert unchanged.status_code == 200, unchanged.text


@pytest.mark.anyio
@pytest.mark.parametrize("replacement", [None, OTHER])
async def test_stale_lease_save_preserves_or_rejects_frozen_plan(
    runtime_worker: RuntimeWorker, native_redis_client: Redis, replacement: str | None
) -> None:
    """Atomic persistence preserves absent plans and rejects contradictory ones.

    Args:
        runtime_worker: Signed public worker workflow using real Redis.
        native_redis_client: Authoritative disposable lease store.
        replacement: An omitted stale plan or a conflicting replacement.
    """
    registered = await runtime_worker.post(
        "plan", applicable_identity_suffixes=[LATVIAN]
    )
    assert registered.status_code == 200, registered.text
    stale = t.cast(Lease, dict(runtime_worker.lease))
    if replacement is not None:
        stale["applicable_identity_suffixes"] = [replacement]
    saved = await save_lease(redis=native_redis_client, lease=stale)
    assert saved is (replacement is None)
    changed = await runtime_worker.post("plan", applicable_identity_suffixes=[OTHER])
    assert changed.status_code == 409, changed.text
