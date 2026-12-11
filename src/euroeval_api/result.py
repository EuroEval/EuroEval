"""Worker result submission endpoint."""

from __future__ import annotations

import hashlib
import json
import math
import time
import typing as t
from dataclasses import dataclass

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic_core import from_json
from redis.asyncio import Redis

from euroeval_worker.types import parse_identity_suffixes

from . import progress, state
from .auth import authenticate, enforce_rate_limit
from .canary import CANARY_RESULT_DATASET
from .coverage import read_coverage, remember_covered_plan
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


@router.post("/api/worker/plan")
async def plan(request: Request) -> JSONResponse:
    """Register an immutable runtime plan and return freshly verified coverage.

    Args:
        request: Authenticated worker registration request.

    Returns:
        Frozen identities and currently reusable coverage.

    Raises:
        HTTPException: If admission, ownership or coverage validation fails.
    """
    identity = await authenticate(request=request)
    redis = await get_redis(request=request)
    await enforce_rate_limit(
        redis=redis,
        key=f"euroeval:worker:limit:plan:{identity['hash']}",
        limit=60,
        window_seconds=3600,
    )
    body = await read_json(request=request, limit=32 * 1024)
    require_protocol(body=body)
    lease_id = body.get("lease_id")
    if not isinstance(lease_id, str):
        raise HTTPException(400, "lease_id is required.")
    if body.get("applicable_identity_suffixes") is None:
        raise HTTPException(422, "applicable_identity_suffixes is required.")
    lease = await require_live_lease(
        redis=redis, lease_id=lease_id, contributor=identity["contributor"]
    )
    mutex = await acquire_renewable_issue_mutex(
        redis=redis, issue=lease["issue_number"]
    )
    if mutex is None:
        raise HTTPException(503, "Issue is busy.")
    try:
        github = GitHub(http=get_http(request=request))
        await mutex.assert_owned()
        require_lease_ownership(
            issue=await github.get_issue(number=lease["issue_number"]), lease=lease
        )
        await mutex.assert_owned()
        await accept_applicable_scope(
            redis=redis, lease=lease, value=body["applicable_identity_suffixes"]
        )
        coverage = await read_coverage(
            http=get_http(request=request),
            model_id=lease["model_id"],
            identity_suffixes=lease["applicable_identity_suffixes"],
        )
        await mutex.assert_owned()
        await require_live_lease(
            redis=redis, lease_id=lease_id, contributor=identity["contributor"]
        )
        require_lease_ownership(
            issue=await github.get_issue(number=lease["issue_number"]), lease=lease
        )
        if (
            set(lease["applicable_identity_suffixes"])
            <= set(coverage["covered_identity_suffixes"])
            and not coverage["covered_records"]
        ):
            await remember_covered_plan(redis=redis, lease=lease)
            raise HTTPException(
                409,
                detail={
                    "code": "already_covered",
                    "error": "Canonical results already cover this runtime plan.",
                },
            )
        return JSONResponse(
            {
                "protocol_version": PROTOCOL_VERSION,
                "applicable_identity_suffixes": body["applicable_identity_suffixes"],
                "covered_identity_suffixes": coverage["covered_identity_suffixes"],
            }
        )
    finally:
        await mutex.release()


async def accept_applicable_scope(*, redis: Redis, lease: Lease, value: object) -> None:
    """Freeze a canonical runtime plan while the caller owns the issue mutex.

    Args:
        redis: Authoritative lease store.
        lease: Current owned lease, updated with its selected full plan.
        value: Worker-selected ordinary result identities.

    Raises:
        HTTPException: If the plan is malformed, changed, or ownership was lost.
    """
    current = await require_live_lease(
        redis=redis, lease_id=lease["lease_id"], contributor=lease["contributor"]
    )
    previous = current.get("applicable_identity_suffixes")
    if value is None:
        if not previous:
            raise HTTPException(
                426,
                detail={
                    "code": "worker_update_required",
                    "error": "Register a runtime plan before uploading results.",
                },
            )
        lease.update(current)
        return
    try:
        plan = list(parse_identity_suffixes(value))
    except ValueError as error:
        raise HTTPException(422, "Malformed ordinary evaluation plan.") from error
    if any(
        not json.loads(item)[0]
        or str(json.loads(item)[0]).startswith(CANARY_RESULT_DATASET)
        for item in plan
    ):
        raise HTTPException(422, "Evaluation plan must contain ordinary identities.")
    if previous is not None and set(previous) != set(plan):
        raise HTTPException(409, "Applicable evaluation plan changed.")
    current["applicable_identity_suffixes"] = previous or plan
    if not await state.save_lease(redis=redis, lease=current):
        raise HTTPException(409, "Lease ownership changed.")
    lease.update(current)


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
        await mutex.assert_owned()
        await accept_applicable_scope(
            redis=redis, lease=lease, value=body.get("applicable_identity_suffixes")
        )
        validate_planned_identity(lease=lease, identity=checked["identity"])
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
            await mutex.assert_owned()
            await require_live_lease(
                redis=redis, lease_id=lease_id, contributor=identity["contributor"]
            )
            require_lease_ownership(
                issue=await github.get_issue(number=lease["issue_number"]), lease=lease
            )
            await track_result_upload(redis=redis, evidence=context)
            claim = "uploaded"
        else:
            claim = await reserve_result_identity(redis=redis, evidence=context)
    finally:
        await mutex.release()
    if claim == "uploaded":
        await progress.reconcile_evaluation_progress(
            http=get_http(request=request), redis=redis, identity=identity, lease=lease
        )
        return context.receipt(status="duplicate")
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


def validate_planned_identity(*, lease: Lease, identity: str) -> None:
    """Require ordinary uploads to belong to the lease's frozen runtime plan.

    Args:
        lease: Authoritative lease with a registered ordinary plan.
        identity: Validated canonical full result identity.

    Raises:
        HTTPException: If a result is outside the plan or its canary instruction.
    """
    parts = json.loads(identity)
    dataset = parts[1]
    if dataset == CANARY_RESULT_DATASET or dataset.startswith(
        CANARY_RESULT_DATASET + "-"
    ):
        if lease.get("contamination_canary", {}).get("status") != "required":
            raise HTTPException(422, "The lease does not require a canary result.")
        return
    suffix = json.dumps(parts[1:], ensure_ascii=False, separators=(",", ":"))
    if suffix not in lease.get("applicable_identity_suffixes", []):
        raise HTTPException(422, "Uploaded work is outside the frozen runtime plan.")
