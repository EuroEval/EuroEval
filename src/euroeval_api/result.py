"""Worker result submission endpoint."""

from __future__ import annotations

import hashlib
import math
import time
import typing as t
from dataclasses import dataclass

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic_core import from_json
from redis.asyncio import Redis

from . import progress, state
from .auth import authenticate, enforce_rate_limit
from .dependencies import (
    PROTOCOL_VERSION,
    get_http,
    get_redis,
    read_json,
    require_protocol,
)
from .eee import validate_record
from .github import GitHub, require_lease_ownership
from .leases import Lease, require_live_lease
from .markers import timestamp
from .policy import expected_scope
from .staging import upload_checkpoint, upload_staging
from .state import (
    ResultEvidence,
    abort_result_identity,
    acquire_renewable_issue_mutex,
    complete_result_identity,
    identity_key,
    redis_get_json,
    release_result_reservation,
    reserve_result_identity,
    track_result_upload,
)

router = APIRouter()


@router.post("/api/worker/result")
async def result(request: Request) -> JSONResponse:
    """Validate and stage one exact worker result record.

    Args:
        request:
            Incoming result request.

    Returns:
        Protocol receipt for the uploaded or duplicate record.

    Raises:
        HTTPException:
            If authentication, validation, ownership, or upload fails, or staging
            outlives its original lease authorisation.
    """
    identity = await authenticate(request=request)
    redis = await get_redis(request=request)
    await enforce_rate_limit(
        redis=redis,
        key=f"euroeval:worker:limit:result:{identity['hash']}",
        limit=500,
        window_seconds=3600,
    )
    body = await read_json(request=request, limit=2 * 1024 * 1024)
    require_protocol(body=body)
    fields = (
        "lease_id",
        "issue_number",
        "language",
        "model_id",
        "model_revision",
        "euroeval_version",
        "image_digest",
        "worker_version",
        "record_json",
        "digest",
    )
    for field in fields:
        if field not in body:
            raise HTTPException(status_code=400, detail=f"{field} is required.")
    issue_number = body.get("issue_number")
    if (
        any(
            not isinstance(body.get(field), str)
            for field in fields
            if field != "issue_number"
        )
        or isinstance(issue_number, bool)
        or not isinstance(issue_number, int | float)
        or abs(issue_number) > 2**53 - 1
        or not math.isfinite(issue_number)
        or int(issue_number) != issue_number
    ):
        raise HTTPException(
            status_code=400, detail="Result contract fields have invalid types."
        )
    lease_id = t.cast(str, body["lease_id"])
    lease = await require_live_lease(
        redis=redis, lease_id=lease_id, contributor=identity["contributor"]
    )
    github = GitHub(http=get_http(request=request))
    issue = await github.get_issue(number=lease["issue_number"])
    require_lease_ownership(issue=issue, lease=lease)
    _verify_contract(body=body, lease=lease)
    record_json = t.cast(str, body["record_json"])
    digest = hashlib.sha256(record_json.encode("utf-8")).hexdigest()
    if body["digest"] != digest:
        raise HTTPException(
            status_code=422, detail="digest does not match the UTF-8 record_json bytes."
        )
    try:
        record: object = from_json(record_json, allow_inf_nan=False)
    except (ValueError, TypeError):
        raise HTTPException(
            status_code=422, detail="record_json must be valid JSON."
        ) from None
    checked = validate_record(
        record=record,
        model_id=lease["model_id"],
        revision=lease["model_revision"],
        language=lease["language"],
        euroeval_version=lease["euroeval_version"],
        model_type=lease["model_type"],
        require_revision=lease.get("record_revision_required") is True,
    )
    reservation_key = identity_key(identity=checked["identity"])
    path = f"volunteer/submissions/{lease_id}/results/{digest}.json"
    existing = await redis_get_json(redis=redis, key=reservation_key)
    if existing and existing.get("digest") != digest:
        raise HTTPException(
            status_code=409,
            detail="This canonical record identity already has a different digest.",
        )
    context = UploadContext(
        lease_id=lease_id,
        issue_number=lease["issue_number"],
        language=lease["language"],
        digest=digest,
        identity=checked["identity"],
        path=path,
        failed=checked["failed"],
        warnings=checked["warnings"],
    )
    if existing and existing.get("status") == "uploaded":
        warnings = existing.get("warnings")
        if not isinstance(warnings, list):
            warnings = checked["warnings"]
        context.path = t.cast(str, existing.get("path") or path)
        context.warnings = warnings
        http = get_http(request=request)
        await upload_checkpoint(
            http=http,
            lease=lease,
            entry={
                "path": context.path,
                "digest": context.digest,
                "identity": context.identity,
                "failed": context.failed,
            },
        )
        await track_result_upload(redis=redis, evidence=context)
        await progress.reconcile_evaluation_progress(
            http=http, redis=redis, identity=identity, lease=lease
        )
        return context.receipt(status="duplicate")
    mutex = await acquire_renewable_issue_mutex(
        redis=redis, issue=lease["issue_number"]
    )
    if mutex is None:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "Issue is busy; retry result submission.",
                "code": "issue_busy",
            },
        )
    try:
        await mutex.assert_owned()
        require_lease_ownership(
            issue=await github.get_issue(number=lease["issue_number"]), lease=lease
        )
        await accept_applicable_scope(
            redis=redis, lease=lease, value=body.get("applicable_identity_suffixes")
        )
        claim = await reserve_result_identity(redis=redis, evidence=context)
    finally:
        await mutex.release()
    if claim in {"busy", "full", "duplicate"}:
        raise HTTPException(status_code=409, detail=f"Result reservation {claim}.")
    completed = False
    try:
        await upload_staging(
            http=get_http(request=request), path=path, content=record_json
        )
        if timestamp(value=lease["expires_at"]) <= time.time() * 1000:
            raise HTTPException(
                status_code=409,
                detail="Lease is absent, expired, or belongs to another contributor.",
            )
        completion = await acquire_renewable_issue_mutex(
            redis=redis, issue=lease["issue_number"]
        )
        if completion is None:
            raise HTTPException(
                status_code=503,
                detail={
                    "error": "Issue is busy; retry result submission.",
                    "code": "issue_busy",
                },
            )
        try:
            await completion.assert_owned()
            require_lease_ownership(
                issue=await github.get_issue(number=lease["issue_number"]), lease=lease
            )
            await upload_checkpoint(
                http=get_http(request=request),
                lease=lease,
                entry={
                    "path": context.path,
                    "digest": context.digest,
                    "identity": context.identity,
                    "failed": context.failed,
                },
            )
            if not await complete_result_identity(redis=redis, evidence=context):
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "Result reservation was replaced during upload; retry safely."
                    ),
                )
            completed = True
            await completion.assert_owned()
            require_lease_ownership(
                issue=await github.get_issue(number=lease["issue_number"]), lease=lease
            )
            await track_result_upload(redis=redis, evidence=context, expiry=True)
        finally:
            await completion.release()
    except BaseException as error:
        assignment_lost = (
            isinstance(error, HTTPException)
            and isinstance(error.detail, dict)
            and error.detail.get("code") == "lease_assignment_lost"
        )
        if completed and assignment_lost:
            await release_result_reservation(
                redis=redis, key=reservation_key, digest=digest, lease_id=lease_id
            )
        else:
            await abort_result_identity(
                redis=redis, key=reservation_key, digest=digest, lease_id=lease_id
            )
        raise
    await progress.reconcile_evaluation_progress(
        http=get_http(request=request), redis=redis, identity=identity, lease=lease
    )
    return context.receipt(status="uploaded", status_code=201)


@dataclass
class UploadContext(ResultEvidence):
    """Validated upload evidence with a worker-facing receipt."""

    def receipt(self, *, status: str, status_code: int = 200) -> JSONResponse:
        """Build the protocol receipt from captured upload evidence.

        Args:
            status:
                Upload or duplicate outcome.
            status_code:
                HTTP outcome, defaulting to success.

        Returns:
            Worker-facing receipt.
        """
        return JSONResponse(
            status_code=status_code,
            content={
                "protocol_version": PROTOCOL_VERSION,
                "status": status,
                "digest": self.digest,
                "identity": self.identity,
                "path": self.path,
                "warnings": self.warnings,
            },
        )


def _verify_contract(body: dict[str, object], lease: Lease) -> None:
    """Compare every submitted lease field exactly.

    Args:
        body:
            Submitted result contract.
        lease:
            Authoritative lease metadata.

    Raises:
        HTTPException:
            If the contract differs from the lease.
    """
    expected = {
        "issue_number": lease["issue_number"],
        "language": lease["language"],
        "model_id": lease["model_id"],
        "model_revision": lease["model_revision"],
        "euroeval_version": lease["euroeval_version"],
        "image_digest": lease["image_digest"],
        "worker_version": lease["worker_version"],
    }
    if any(body.get(key) != value for key, value in expected.items()):
        raise HTTPException(
            status_code=422,
            detail="Result contract does not exactly match the active lease.",
        )


async def accept_applicable_scope(*, redis: Redis, lease: Lease, value: object) -> None:
    """Freeze a full trusted plan while the caller owns the issue mutex.

    Args:
        redis: Authoritative lease store.
        lease: Current owned lease, updated with its selected full plan.
        value: Worker-selected ordinary result identities.

    Raises:
        HTTPException: If the plan is untrusted, changed, or ownership was lost.
    """
    if value is None:
        return
    trusted = expected_scope(
        euroeval_version=lease["euroeval_version"],
        model_type=lease["model_type"],
        language=lease["language"],
    )
    if (
        not isinstance(value, list)
        or not all(isinstance(item, str) for item in value)
        or len(value) != len(set(value))
        or not any(
            set(value) == set(group)
            for group in trusted["allowed_identity_suffix_sets"]
        )
    ):
        raise HTTPException(
            422, "Applicable evaluation plan is not a trusted complete scope."
        )
    current = t.cast(
        Lease | None,
        await state.get_lease_by_id(redis=redis, lease_id=lease["lease_id"]),
    )
    if current is None or current.get("released"):
        raise HTTPException(409, "Lease ownership changed.")
    previous = current.get("applicable_identity_suffixes")
    if previous is not None and set(previous) != set(value):
        raise HTTPException(409, "Applicable evaluation plan changed.")
    current["applicable_identity_suffixes"] = value
    if not await state.save_lease(redis=redis, lease=current):
        raise HTTPException(409, "Lease ownership changed.")
    lease.update(current)
