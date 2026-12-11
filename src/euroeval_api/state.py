"""Atomic Redis state operations used by the volunteer worker."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
import secrets
import time
import typing as t
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime
from typing import TypedDict

from fastapi import HTTPException
from pydantic_core import from_json
from redis.asyncio import Redis

LEASE_TTL_MAX = 21600
LEASE_TOMBSTONE_TTL = 2592000
ISSUE_MUTEX_TTL = 60
ISSUE_MUTEX_RENEW_INTERVAL = 10
MAX_RESULT_RESERVATIONS = 1024


class LeaseRecord(TypedDict):
    """Persisted lease fields needed by atomic state operations."""

    lease_id: str
    issue_number: int
    language: str
    expires_at: str


@dataclass
class ResultEvidence:
    """Validated result identity, lease ownership, and upload metadata."""

    digest: str
    identity: str
    lease_id: str
    issue_number: int
    language: str
    path: str
    failed: int
    warnings: list[str]


async def abort_result_identity(
    redis: Redis, key: str, digest: str, lease_id: str
) -> None:
    """Remove an uploading reservation only for its matching owner.

    Args:
        redis:
            Official asynchronous Redis client.
        key: Persisted Redis key.
        digest: Digest of the incoming result bytes.
        lease_id: Opaque lease identifier.
    """
    await redis.execute_command(
        *[
            "EVAL",
            "local current=redis.call('GET',KEYS[1]); if not current then "
            "return 0 end; local item=cjson.decode(current); if item.digest =="
            " ARGV[1] and item.lease_id == ARGV[2] and item.status == "
            "'uploading' then return redis.call('DEL',KEYS[1]) end; return 0",
            "1",
            key,
            digest,
            lease_id,
        ]
    )


@dataclass
class IssueMutex:
    """Renew a token-owned issue lock and fence every GitHub mutation."""

    token: str
    redis: Redis
    issue: int
    _lost: bool = False
    _stopped: bool = False
    _task: asyncio.Task[None] | None = None
    _renew_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def _renew_loop(self) -> None:
        """Renew while active; background failures irreversibly lose ownership."""
        try:
            while not self._stopped and not self._lost:
                await asyncio.sleep(ISSUE_MUTEX_RENEW_INTERVAL)
                await self._renew()
        except Exception:
            self._lost = True

    async def _renew(self) -> bool:
        """Share an in-flight renewal without recovering a lost token.

        Returns:
            Whether this mutex still owns the Redis key.

        """
        async with self._renew_lock:
            if self._lost or self._stopped:
                return False
            try:
                owned = await renew_issue_mutex(self.redis, self.issue, self.token)
            except Exception:
                self._lost = True
                raise
            self._lost = not owned
            return owned

    async def assert_owned(self, timeout: float | None = None) -> None:
        """Renew and verify ownership immediately before a GitHub mutation.

        Args:
            timeout (optional): Maximum renewal duration in seconds.

        Raises:
            HTTPException: If ownership was lost.
        """
        async with asyncio.timeout(timeout):
            if not await self._renew():
                raise HTTPException(409, "Issue mutex was lost before a mutation.")

    async def release(self, timeout: float | None = None) -> None:
        """Stop renewal and remove only this token's mutex within the deadline.

        Args:
            timeout (optional): Maximum cleanup duration in seconds.
        """
        self._stopped = True
        async with asyncio.timeout(timeout):
            if self._task:
                self._task.cancel()
                with suppress(asyncio.CancelledError):
                    await self._task
            if not self._lost and await renew_issue_mutex(
                self.redis, self.issue, self.token
            ):
                await release_issue_mutex(self.redis, self.issue, self.token)


async def acquire_renewable_issue_mutex(redis: Redis, issue: int) -> IssueMutex | None:
    """Acquire an issue mutex and start its renewal task.

    Args:
        redis:
            Official asynchronous Redis client.
        issue: Evaluation request number.

    Returns:
        The requested protocol value or operation result.
    """
    token = await acquire_issue_mutex(redis, issue)
    if token is None:
        return None
    lock = IssueMutex(token, redis, issue)
    lock._task = asyncio.create_task(lock._renew_loop())
    return lock


async def release_issue_mutex(
    redis: Redis, issue: int, token: str, timeout: float | None = None
) -> None:
    """Release an issue mutex only while the token still owns it.

    Args:
        redis:
            Official asynchronous Redis client.
        issue: Evaluation request number.
        token: Opaque mutex owner token.
        timeout: Optional I/O deadline in seconds.
    """
    async with asyncio.timeout(timeout):
        await redis.execute_command(
            *[
                "EVAL",
                "if redis.call('GET',KEYS[1]) == ARGV[1] then return "
                "redis.call('DEL',KEYS[1]) else return 0 end",
                "1",
                mutex_key(issue),
                token,
            ]
        )


def mutex_key(issue: int) -> str:
    """Locate the shared mutex for an evaluation request.

    Args:
        issue:
            Evaluation request number.

    Returns:
        The requested protocol value or operation result.
    """
    return f"euroeval:worker:mutex:{issue}"


async def renew_issue_mutex(
    redis: Redis, issue: int, token: str, timeout: float | None = None
) -> bool:
    """Renew an issue mutex only while the token still owns it.

    Args:
        redis:
            Official asynchronous Redis client.
        issue: Evaluation request number.
        token: Opaque mutex owner token.
        timeout: Optional I/O deadline in seconds.

    Returns:
        Whether the operation succeeded without losing ownership.
    """
    async with asyncio.timeout(timeout):
        return (
            str(
                await redis.execute_command(
                    *[
                        "EVAL",
                        "if redis.call('GET',KEYS[1]) == ARGV[1] then return "
                        "redis.call('EXPIRE',KEYS[1],ARGV[2]) else return 0 end",
                        "1",
                        mutex_key(issue),
                        token,
                        str(ISSUE_MUTEX_TTL),
                    ]
                )
            )
            == "1"
        )


async def acquire_issue_mutex(redis: Redis, issue: int) -> str | None:
    """Acquire an issue mutex without replacing its current owner.

    Args:
        redis:
            Official asynchronous Redis client.
        issue: Evaluation request number.

    Returns:
        The requested protocol value or operation result.
    """
    token = secrets.token_urlsafe(nbytes=12)
    return (
        token
        if await redis.set(mutex_key(issue), token, ex=ISSUE_MUTEX_TTL, nx=True)
        else None
    )


async def complete_result_identity(redis: Redis, evidence: ResultEvidence) -> bool:
    """Complete a reservation only for matching bytes and lease owner.

    Args:
        redis:
            Official asynchronous Redis client.
        evidence:
            Validated result and its owning lease.

    Returns:
        Whether the operation succeeded without losing ownership.
    """
    script = (
        "local current=redis.call('GET',KEYS[1]); if not current then "
        "return 0 end; local item=cjson.decode(current); if item.digest ~="
        " ARGV[1] or item.lease_id ~= ARGV[2] then return 0 end; "
        "redis.call('SET',KEYS[1],ARGV[3],'EX',ARGV[4]); return 1"
    )
    return (
        str(
            await redis.execute_command(
                *[
                    "EVAL",
                    script,
                    "1",
                    identity_key(identity=evidence.identity),
                    evidence.digest,
                    evidence.lease_id,
                    _reservation_json(evidence=evidence, status="uploaded"),
                    str(LEASE_TOMBSTONE_TTL),
                ]
            )
        )
        == "1"
    )


def _reservation_json(evidence: ResultEvidence, status: str) -> str:
    """Serialise reservation state without duplicating identity or receipt fields.

    Args:
        evidence:
            Validated result and its owning lease.
        status:
            State selected by the reservation operation.

    Returns:
        Persisted reservation JSON.
    """
    return json.dumps(
        {
            "digest": evidence.digest,
            "lease_id": evidence.lease_id,
            "status": status,
            "issue_number": evidence.issue_number,
            "language": evidence.language,
            "path": evidence.path,
            "warnings": evidence.warnings,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def identity_key(identity: str) -> str:
    """Locate the reservation for a logical result identity.

    Args:
        identity:
            Logical result identity digest.

    Returns:
        The requested protocol value or operation result.
    """
    digest = hashlib.sha256(identity.encode()).hexdigest()
    return f"euroeval:worker:record-identity:{digest}"


async def delete_lease(
    redis: Redis, lease: LeaseRecord, timeout: float | None = None
) -> None:
    """Remove the live lease and retain its released tombstone.

    Args:
        redis:
            Official asynchronous Redis client.
        lease: Persisted lease record.
        timeout: Optional I/O deadline in seconds.
    """
    async with asyncio.timeout(timeout):
        script = (
            "local current=redis.call('GET',KEYS[1]); if current then local "
            "item=cjson.decode(current); if item.lease_id == ARGV[1] then "
            "redis.call('DEL',KEYS[1]) end end; local "
            "byid=redis.call('GET',KEYS[2]); if byid then local "
            "item=cjson.decode(byid); if item.lease_id == ARGV[1] then "
            "item.released=true; "
            "redis.call('SET',KEYS[2],cjson.encode(item),'EX',ARGV[2]) end "
            "end; return 1"
        )
        await redis.execute_command(
            *[
                "EVAL",
                script,
                "2",
                issue_lease_key(lease["issue_number"], lease["language"]),
                lease_key(lease["lease_id"]),
                lease["lease_id"],
                str(LEASE_TOMBSTONE_TTL),
            ]
        )


def issue_lease_key(issue: int, language: str) -> str:
    """Locate the active lease for an evaluation request and language.

    Args:
        issue:
            Evaluation request number.
        language: Requested language.

    Returns:
        The requested protocol value or operation result.
    """
    return f"euroeval:worker:lease:{issue}:{language}"


def lease_key(lease_id: str) -> str:
    """Locate a persisted lease by its opaque identifier.

    Args:
        lease_id:
            Opaque lease identifier.

    Returns:
        The requested protocol value or operation result.
    """
    return f"euroeval:worker:lease-id:{lease_id}"


async def get_lease_by_id(redis: Redis, lease_id: str) -> LeaseRecord | None:
    """Read an active or released lease by identifier.

    Args:
        redis:
            Official asynchronous Redis client.
        lease_id: Opaque lease identifier.

    Returns:
        The requested protocol value or operation result.
    """
    return t.cast(
        LeaseRecord | None, await redis_get_json(redis=redis, key=lease_key(lease_id))
    )


async def redis_get_json(redis: Redis, key: str) -> object | None:
    """Read persisted JSON, treating malformed or missing Redis values as absent.

    Args:
        redis: Official asynchronous Redis client.
        key: Persisted key.

    Returns:
        Decoded JSON or None, matching the existing broker's read contract.
    """
    raw = await redis.get(key)
    if not isinstance(raw, str):
        return None
    try:
        return from_json(raw, allow_inf_nan=False)
    except ValueError:
        return None


async def get_lease_for_issue(
    redis: Redis, issue: int, language: str
) -> LeaseRecord | None:
    """Read the live lease for an evaluation request and language.

    Args:
        redis:
            Official asynchronous Redis client.
        issue: Evaluation request number.
        language: Requested language.

    Returns:
        The requested protocol value or operation result.
    """
    return t.cast(
        LeaseRecord | None,
        await redis_get_json(redis=redis, key=issue_lease_key(issue, language)),
    )


def lease_ttl() -> int:
    """Read the configured lease lifetime within the supported bounds.

    Returns:
        Lifetime in seconds, bounded to sixty seconds through six hours.
    """
    try:
        value = float(os.getenv("VOLUNTEER_LEASE_SECONDS", "1800"))
    except ValueError:
        return 1800
    return (
        max(60, min(LEASE_TTL_MAX, math.floor(value))) if math.isfinite(value) else 1800
    )


async def put_lease(
    redis: Redis, lease: LeaseRecord, timeout: float | None = None
) -> bool:
    """Insert a lease without replacing another live owner.

    Args:
        redis:
            Official asynchronous Redis client.
        lease: Persisted lease record.
        timeout: Optional I/O deadline in seconds.

    Returns:
        Whether the operation succeeded without losing ownership.
    """
    async with asyncio.timeout(timeout):
        ttl = _lease_storage_ttl(lease=lease)
        script = (
            "local issue=redis.call('GET',KEYS[1]); local "
            "byid=redis.call('GET',KEYS[2]); if issue or byid then if not "
            "issue or not byid or issue ~= ARGV[1] or byid ~= ARGV[1] then "
            "return 0 end; local item=cjson.decode(issue); if item.lease_id ~="
            " ARGV[3] then return 0 end; return 1 end; "
            "redis.call('SET',KEYS[1],ARGV[1],'EX',ARGV[2]); "
            "redis.call('SET',KEYS[2],ARGV[1],'EX',ARGV[2]); return 1"
        )
        raw = json.dumps(lease, separators=(",", ":"), ensure_ascii=False)
        return (
            str(
                await redis.execute_command(
                    *[
                        "EVAL",
                        script,
                        "2",
                        issue_lease_key(lease["issue_number"], lease["language"]),
                        lease_key(lease["lease_id"]),
                        raw,
                        str(ttl),
                        lease["lease_id"],
                    ]
                )
            )
            == "1"
        )


def _lease_storage_ttl(lease: LeaseRecord) -> int:
    """Retain a lease tombstone beyond its remaining lifetime.

    Args:
        lease: Persisted lease record.

    Returns:
        Storage lifetime in seconds, including the tombstone retention period.
    """
    expires_at = datetime.fromisoformat(lease["expires_at"].replace("Z", "+00:00"))
    return (
        max(60, math.ceil(expires_at.timestamp() - time.time())) + LEASE_TOMBSTONE_TTL
    )


async def reclaim_expired_lease(redis: Redis, lease: LeaseRecord) -> bool:
    """Atomically reclaim an expired lease and its matching reservations.

    Args:
        redis:
            Official asynchronous Redis client.
        lease: Persisted lease record.

    Returns:
        Whether the operation succeeded without losing ownership.
    """
    raw = await redis.execute_command(
        *["SMEMBERS", result_reservations_key(lease["lease_id"])]
    )
    if not isinstance(raw, set) or len(raw) > MAX_RESULT_RESERVATIONS:
        return False
    records = []
    for value in raw:
        try:
            item = json.loads(value)
            if (
                not isinstance(item.get("identity"), str)
                or not item["identity"]
                or not re.fullmatch(r"[0-9a-f]{64}", item.get("digest", ""))
            ):
                return False
            records.append({"identity": item["identity"], "digest": item["digest"]})
        except (ValueError, AttributeError, TypeError):
            return False
    try:
        expiry = datetime.fromisoformat(
            lease["expires_at"].replace("Z", "+00:00")
        ).timestamp()
    except ValueError:
        return False
    if not math.isfinite(expiry) or expiry > time.time():
        return False
    keys = [
        issue_lease_key(lease["issue_number"], lease["language"]),
        lease_key(lease["lease_id"]),
        result_reservations_key(lease["lease_id"]),
        *[identity_key(r["identity"]) for r in records],
    ]
    script = (
        "local current=redis.call('GET',KEYS[1]); if not current then "
        "return 0 end; local item=cjson.decode(current); if item.lease_id "
        "~= ARGV[1] or item.expires_at ~= ARGV[2] or tonumber(ARGV[3]) > "
        "tonumber(redis.call('TIME')[1]) then return 0 end; local "
        "byid=redis.call('GET',KEYS[2]); if not byid or "
        "cjson.decode(byid).lease_id ~= ARGV[1] then return 0 end; local "
        "records=cjson.decode(ARGV[4]); for i=4,#KEYS do local "
        "value=redis.call('GET',KEYS[i]); if value then local "
        "owned=cjson.decode(value); local record=records[i-3]; if "
        "owned.lease_id == ARGV[1] and owned.digest == record.digest "
        "then redis.call('DEL',KEYS[i]) "
        "end end end; redis.call('DEL',KEYS[3]); "
        "redis.call('DEL',KEYS[1]); redis.call('DEL',KEYS[2]); return 1"
    )
    out = await redis.execute_command(
        *[
            "EVAL",
            script,
            str(len(keys)),
            *keys,
            lease["lease_id"],
            lease["expires_at"],
            str(int(expiry)),
            json.dumps(records, separators=(",", ":")),
        ]
    )
    return str(out) == "1"


def result_reservations_key(lease_id: str) -> str:
    """Locate the result reservations owned by one lease.

    Args:
        lease_id:
            Opaque lease identifier.

    Returns:
        The requested protocol value or operation result.
    """
    return f"euroeval:worker:reservations:{lease_id}"


async def record_worker_decline(
    *, redis: Redis, worker: str, model_id: str, revision: str, reason: str
) -> None:
    """Remember an allowed worker decline for 24 hours.

    Args:
        redis:
            Official asynchronous Redis client.
        worker:
            Authenticated worker credential hash prefix.
        model_id:
            Resolved model identifier.
        revision:
            Resolved model revision.
        reason:
            Supported decline cause.
    """
    if reason not in {"unsafe_model", "evaluation_failed"}:
        return
    await redis.execute_command(
        *[
            "SET",
            worker_decline_key(worker=worker, model_id=model_id, revision=revision),
            reason,
            "EX",
            str(24 * 60 * 60),
        ]
    )


def worker_decline_key(*, worker: str, model_id: str, revision: str) -> str:
    """Locate one worker's decline for a resolved model revision.

    Args:
        worker:
            Authenticated worker credential hash prefix.
        model_id:
            Resolved model identifier.
        revision:
            Resolved model revision.

    Returns:
        Redis key for the decline record.
    """
    return f"euroeval:worker:declined:{worker}:{model_id.lower()}@{revision}"


async def release_result_reservation(
    redis: Redis, key: str, digest: str, lease_id: str
) -> bool:
    """Release one matching result reservation.

    Args:
        redis:
            Official asynchronous Redis client.
        key: Persisted Redis key.
        digest: Digest of the incoming result bytes.
        lease_id: Opaque lease identifier.

    Returns:
        Whether the operation succeeded without losing ownership.
    """
    script = (
        "local current=redis.call('GET',KEYS[1]); if not current then "
        "return 1 end; local item=cjson.decode(current); if item.digest ~="
        " ARGV[1] or item.lease_id ~= ARGV[2] then return 0 end; return "
        "redis.call('DEL',KEYS[1])"
    )
    return (
        str(await redis.execute_command(*["EVAL", script, "1", key, digest, lease_id]))
        == "1"
    )


async def release_result_reservations(
    redis: Redis, records: list[dict[str, str]], lease_id: str
) -> bool:
    """Release a batch only when every reservation is still owned.

    Args:
        redis:
            Official asynchronous Redis client.
        records: Result identities and digests to release together.
        lease_id: Opaque lease identifier.

    Returns:
        Whether the operation succeeded without losing ownership.
    """
    keys = [identity_key(r["identity"]) for r in records] + [
        result_reservations_key(lease_id)
    ]
    script = (
        "local records=cjson.decode(ARGV[1]); for i=1,#KEYS-1 do local "
        "current=redis.call('GET',KEYS[i]); if current then local "
        "item=cjson.decode(current); local record=records[i]; if "
        "item.digest ~= record.digest or item.lease_id ~= ARGV[2] then "
        "return 0 end end end; for i=1,#KEYS-1 do "
        "redis.call('DEL',KEYS[i]) end; redis.call('DEL',KEYS[#KEYS]); "
        "return 1"
    )
    return (
        str(
            await redis.execute_command(
                *[
                    "EVAL",
                    script,
                    str(len(keys)),
                    *keys,
                    json.dumps(records, separators=(",", ":")),
                    lease_id,
                ]
            )
        )
        == "1"
    )


async def reserve_result_identity(redis: Redis, evidence: ResultEvidence) -> str:
    """Atomically reserve a result identity and track its lease owner.

    Args:
        redis:
            Official asynchronous Redis client.
        evidence:
            Validated result and its owning lease.

    Returns:
        The requested protocol value or operation result.
    """
    script = (
        "local function track() if redis.call('SISMEMBER',KEYS[2],ARGV[5])"
        " == 0 and redis.call('SCARD',KEYS[2]) >= tonumber(ARGV[6]) then "
        "return 0 end; redis.call('SADD',KEYS[2],ARGV[5]); "
        "redis.call('EXPIRE',KEYS[2],ARGV[7]); return 1 end; local "
        "current=redis.call('GET',KEYS[1]); if not current then if "
        "track()==0 then return 'full' end; "
        "redis.call('SET',KEYS[1],ARGV[1],'EX',ARGV[4]); return 'reserved'"
        " end; local item=cjson.decode(current); if item.digest ~= ARGV[2]"
        " then return 'busy' end; if item.status == 'uploaded' then if "
        "track()==0 then return 'full' end; return 'duplicate' end; if "
        "item.lease_id == ARGV[3] then if track()==0 then return 'full' "
        "end; return 'retry' end; return 'busy'"
    )
    return str(
        await redis.execute_command(
            *[
                "EVAL",
                script,
                "2",
                identity_key(identity=evidence.identity),
                result_reservations_key(lease_id=evidence.lease_id),
                _reservation_json(evidence=evidence, status="uploading"),
                evidence.digest,
                evidence.lease_id,
                "86400",
                _reservation_entry(evidence=evidence),
                str(MAX_RESULT_RESERVATIONS),
                str(LEASE_TOMBSTONE_TTL),
            ]
        )
    )


def _reservation_entry(evidence: ResultEvidence) -> str:
    """Serialise the identity tracked for lease cleanup.

    Args:
        evidence:
            Validated result and its owning lease.

    Returns:
        Identity and digest JSON shared by reservation and upload tracking.
    """
    return json.dumps(
        {"digest": evidence.digest, "identity": evidence.identity},
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )


async def save_lease(redis: Redis, lease: LeaseRecord) -> bool:
    """Update a current lease without erasing or changing its frozen runtime plan.

    Args:
        redis:
            Official asynchronous Redis client.
        lease: Persisted lease record.

    Returns:
        Whether the operation succeeded without losing ownership.
    """
    ttl = _lease_storage_ttl(lease=lease)
    script = (
        "local current=redis.call('GET',KEYS[1]); if not current then "
        "return 0 end; local item=cjson.decode(current); if item.lease_id "
        "~= ARGV[1] or item.released then return 0 end; "
        "local raw=ARGV[2]; local proposed=cjson.decode(raw); "
        "local frozen=item.applicable_identity_suffixes; "
        "if frozen and frozen ~= cjson.null then "
        "local plan=proposed.applicable_identity_suffixes; "
        "if plan == cjson.null then return 0 end; if plan then "
        "if #plan ~= #frozen then return 0 end; local seen={}; "
        "for _,value in ipairs(frozen) do seen[value]=true end; "
        "for _,value in ipairs(plan) do if not seen[value] then return 0 end; "
        "seen[value]=nil end; "
        "else raw=string.sub(raw,1,-2)..',\"applicable_identity_suffixes\":'"
        "..cjson.encode(frozen)..'}' end end; "
        "redis.call('SET',KEYS[1],raw,'EX',ARGV[3]); "
        "redis.call('SET',KEYS[2],raw,'EX',ARGV[3]); return 1"
    )
    raw = json.dumps(lease, separators=(",", ":"), ensure_ascii=False)
    return (
        str(
            await redis.execute_command(
                *[
                    "EVAL",
                    script,
                    "2",
                    issue_lease_key(lease["issue_number"], lease["language"]),
                    lease_key(lease["lease_id"]),
                    lease["lease_id"],
                    raw,
                    str(ttl),
                ]
            )
        )
        == "1"
    )


async def track_result_upload(
    redis: Redis, evidence: ResultEvidence, *, expiry: bool = False
) -> None:
    """Record uploaded evidence and extend its retention after completion.

    Args:
        redis:
            Official asynchronous Redis client.
        evidence:
            Validated result and its owning lease.
        expiry (optional):
            Whether completion extends the result index retention.
    """
    entry = json.dumps(
        {
            "digest": evidence.digest,
            "identity": evidence.identity,
            "path": evidence.path,
            "failed": evidence.failed,
            "warnings": evidence.warnings,
        },
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    reservation_entry = _reservation_entry(evidence=evidence)
    results_key = f"euroeval:worker:results:{evidence.lease_id}"
    reservations_key = result_reservations_key(lease_id=evidence.lease_id)
    await redis.execute_command(*["SADD", results_key, entry])
    await redis.execute_command(*["SADD", reservations_key, reservation_entry])
    if expiry:
        for key in (results_key, reservations_key):
            await redis.execute_command(*["EXPIRE", key, str(LEASE_TOMBSTONE_TTL)])


async def worker_declined(
    *, redis: Redis, worker: str, model_id: str, revision: str
) -> bool:
    """Read whether a worker declined this exact model revision.

    Args:
        redis:
            Official asynchronous Redis client.
        worker:
            Authenticated worker credential hash prefix.
        model_id:
            Resolved model identifier.
        revision:
            Resolved model revision.

    Returns:
        Whether an unexpired decline exists.
    """
    return (
        str(
            await redis.execute_command(
                *[
                    "EXISTS",
                    worker_decline_key(
                        worker=worker, model_id=model_id, revision=revision
                    ),
                ]
            )
        )
        == "1"
    )
