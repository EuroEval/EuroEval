"""Best-effort volunteer progress comments backed by fresh staged coverage."""

from __future__ import annotations

import hashlib
import json
import logging
import time
import typing as t

import httpx
from fastapi import HTTPException
from redis.asyncio import Redis

from . import markers, state
from .coverage import read_coverage
from .github import GitHub, GithubIssue, require_lease_ownership
from .grants import UserGrants, WorkerIdentity, app_grant_enabled
from .leases import Lease

logger = logging.getLogger(__name__)
_PREFIX = "euroeval:worker:progress:"


async def reconcile_pending_progress(
    *, http: httpx.AsyncClient, redis: Redis, identity: WorkerIdentity
) -> None:
    """Catch up this volunteer's deferred comments after authentication.

    Args:
        http: Shared provider client.
        redis: Authoritative worker state.
        identity: Authenticated volunteer.
    """
    if not app_grant_enabled():
        return
    try:
        pending = await redis.hgetall(_PREFIX + identity["contributor"].casefold())
        for raw in pending.values():
            lease = t.cast(Lease, json.loads(raw))
            await reconcile_evaluation_progress(
                http=http, redis=redis, identity=identity, lease=lease
            )
    except Exception:
        logger.warning("Pending progress comments could not be refreshed.")


async def reconcile_evaluation_progress(
    *, http: httpx.AsyncClient, redis: Redis, identity: WorkerIdentity, lease: Lease
) -> None:
    """Attempt a fresh progress update without failing an acknowledged evaluation.

    Args:
        http: Shared provider client.
        redis: Authoritative worker state.
        identity: Authenticated volunteer.
        lease: Producing lease, including its selected ordinary evaluation plan.
    """
    if not app_grant_enabled():
        return
    key = _PREFIX + identity["contributor"].casefold()
    try:
        await redis.hset(key, lease["lease_id"], json.dumps(lease))
        await _deliver(http=http, redis=redis, identity=identity, lease=lease)
        await redis.hdel(key, lease["lease_id"])
    except Exception:
        logger.warning("Progress comment deferred; evaluation results remain saved.")


async def _deliver(
    *, http: httpx.AsyncClient, redis: Redis, identity: WorkerIdentity, lease: Lease
) -> None:
    """Fence one comment against a live lease or signed finalised submission.

    Args:
        http: Shared provider client.
        redis: Authoritative worker state.
        identity: Authenticated volunteer.
        lease: Original producing lease.

    Raises:
        HTTPException: If current authority or comment delivery cannot be confirmed.
    """
    plan = lease.get("applicable_identity_suffixes")
    if not plan:
        return
    mutex = await state.acquire_renewable_issue_mutex(
        redis=redis, issue=lease["issue_number"]
    )
    if mutex is None:
        raise HTTPException(503, "Issue is busy.")
    github = GitHub(http=http)

    async def current() -> tuple[GithubIssue, markers.VolunteerMarker, bool]:
        """Read current signed authority, rejecting stale or changed requests.

        Returns:
            Fresh issue, signed marker and whether finalisation is complete.

        Raises:
            HTTPException: If signed ownership has changed.
        """
        await mutex.assert_owned()
        issue = await github.get_issue(number=lease["issue_number"])
        marker = markers.parse_volunteer_marker(body=issue["body"])
        if (
            marker is None
            or not markers.verify_volunteer_marker(
                issue_number=issue["number"], marker=marker
            )
            or markers.extract_model_id(title=issue["title"], body=issue["body"])
            != lease["model_id"]
            or lease["language"] not in markers.selected_languages(body=issue["body"])
            or lease["contributor"].casefold() != identity["contributor"].casefold()
        ):
            raise HTTPException(409, "Progress ownership changed.")
        completed = any(
            item["submission_id"] == lease["lease_id"]
            and item["language"] == lease["language"]
            and item["verified_contributor"].casefold()
            == identity["contributor"].casefold()
            and item["status"] in {"submitted", "accepted"}
            for item in marker.get("submissions", [])
        )
        if not completed:
            require_lease_ownership(issue=issue, lease=lease)
            live = await state.get_lease_by_id(redis=redis, lease_id=lease["lease_id"])
            if (
                not live
                or live.get("released")
                or markers.timestamp(live["expires_at"]) <= time.time() * 1000
            ):
                raise HTTPException(409, "Progress lease expired.")
        return issue, marker, completed

    async def assert_owned() -> None:
        """Recheck authorisation immediately before a comment mutation."""
        await current()

    async def prepare_body() -> str:
        """Compute progress from fresh coverage immediately before writing.

        Returns:
            Public progress or finalised-language completion text.

        Raises:
            HTTPException: If no ordinary result is durably staged yet.
        """
        issue, marker, completed = await current()
        name = language_name(language=lease["language"])
        if completed:
            selected = markers.selected_languages(body=issue["body"])
            finished = {
                item["language"]
                for item in marker.get("submissions", [])
                if item["status"] in {"submitted", "accepted"}
            }
            remaining = len(set(selected) - finished)
            receipt = await state.redis_get_json(
                redis=redis, key=f"euroeval:worker:finalisation:{lease['lease_id']}"
            )
            invalid = (
                receipt.get("invalid_benchmarks", [])
                if isinstance(receipt, dict)
                else []
            )
            if invalid:
                return (
                    f"I've finished this model for {name}, with "
                    f"{len(invalid)} terminal invalid evaluations reported for review. "
                    f"There are {remaining} languages to go now."
                )
            return (
                f"I've now evaluated this model for {name}. "
                f"There are {remaining} languages to go now."
            )
        coverage = await read_coverage(
            http=http, model_id=lease["model_id"], identity_suffixes=plan
        )
        count = len(set(plan) & set(coverage["covered_identity_suffixes"]))
        if count == 0:
            raise HTTPException(409, "No durable ordinary result is available yet.")
        return (
            f"This model has now been evaluated on {count}/{len(plan)} "
            f"{name} evaluations now."
        )

    try:
        progress_key = hashlib.sha256(
            f"{lease['issue_number']}:{lease['model_id']}:{lease['language']}".encode()
        ).hexdigest()
        confirmed = await UserGrants(http=http, redis=redis).ensure_progress_comment(
            identity=identity,
            issue_number=lease["issue_number"],
            progress_key=progress_key,
            prepare_body=prepare_body,
            assert_owned=assert_owned,
        )
        if not confirmed:
            raise HTTPException(502, "Comment write remains unconfirmed.")
    finally:
        await mutex.release()


def language_name(language: str) -> str:
    """Return the full public name of a supported queue language.

    Args:
        language: Queue language code.

    Returns:
        Full language name.

    Raises:
        ValueError: If the language is not supported by the queue.
    """
    for group, codes in markers.GROUPS.items():
        names = (
            group.split("(", 1)[1].rstrip(")").split(", ") if "(" in group else [group]
        )
        if language in codes:
            return names[codes.index(language)]
    raise ValueError(f"Unsupported queue language: {language}")
