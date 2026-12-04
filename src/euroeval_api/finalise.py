"""Recoverable finalisation of complete, signed volunteer result submissions."""

from __future__ import annotations

import json
import os
import time
import typing as t
from datetime import UTC, datetime

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from redis.asyncio import Redis

from . import markers, progress, state
from .auth import authenticate, enforce_rate_limit
from .coverage import narrow_coverage
from .dependencies import (
    PROTOCOL_VERSION,
    get_http,
    get_redis,
    read_json,
    require_protocol,
)
from .github import GitHub, has_issue_assignee, require_lease_ownership
from .leases import Lease
from .policy import expected_scope
from .result import accept_applicable_scope
from .staging import upload_staging

router = APIRouter()
_RETENTION = 30 * 86400


class ResultEntry(t.TypedDict):
    """Uploaded content and its canonical identity."""

    digest: str
    identity: str
    path: str
    failed: t.NotRequired[int]
    warnings: t.NotRequired[list[str]]


class Receipt(t.TypedDict):
    """Durable finalisation progress, retained across retries."""

    status: str
    submission_id: str
    lease: Lease
    entries: list[ResultEntry]
    manifest_path: str
    manifest: t.NotRequired[str]
    matched_identity_suffixes: t.NotRequired[list[str]]
    reused_results: t.NotRequired[list[dict[str, object]]]


@router.post("/api/worker/finalise")
async def finalise(request: Request) -> JSONResponse:
    """Stage a complete manifest and transition only its signed lease to review.

    Args:
        request:
            Authenticated worker finalisation request.

    Returns:
        Ready or already-finalised submission receipt.

    Raises:
        HTTPException:
            If results, lease ownership or issue scope cannot be established.
    """
    identity = await authenticate(request=request)
    redis = await get_redis(request=request)
    await enforce_rate_limit(
        redis=redis,
        key=f"euroeval:worker:limit:finalise:{identity['hash']}",
        limit=30,
        window_seconds=3600,
    )
    body = await read_json(request=request, limit=32 * 1024)
    require_protocol(body=body)
    lease_id = body.get("lease_id")
    if not isinstance(lease_id, str):
        raise HTTPException(status_code=400, detail="lease_id is required.")
    key = f"euroeval:worker:finalisation:{lease_id}"
    old = t.cast(Receipt | None, await state.redis_get_json(redis=redis, key=key))
    github = GitHub(http=get_http(request=request))
    if old and old["status"] == "ready":
        if old["lease"]["contributor"].lower() != identity["contributor"].lower():
            raise HTTPException(status_code=409, detail="Lease is not owned.")
        await _finish_review(
            redis=redis,
            github=github,
            receipt=old,
            retry=True,
            http=get_http(request=request),
        )
        await progress.reconcile_evaluation_progress(
            http=get_http(request=request),
            redis=redis,
            identity=identity,
            lease=old["lease"],
        )
        return JSONResponse(
            {
                "protocol_version": PROTOCOL_VERSION,
                "status": "already_finalised",
                "submission_id": old["submission_id"],
            }
        )
    active = t.cast(
        Lease | None, await state.get_lease_by_id(redis=redis, lease_id=lease_id)
    )
    lease = (
        active
        if active and not active.get("released")
        else old["lease"]
        if old
        else None
    )
    if (
        not lease
        or lease.get("released")
        or lease["contributor"].lower() != identity["contributor"].lower()
        or (not active and (not old or old["status"] != "manifest_uploaded"))
    ):
        raise HTTPException(status_code=409, detail="Lease is absent or not owned.")
    _require_unexpired(lease=lease)
    require_lease_ownership(
        issue=await github.get_issue(number=lease["issue_number"]), lease=lease
    )
    receipt: Receipt = old or {
        "status": "validating",
        "submission_id": lease_id,
        "lease": lease,
        "entries": [],
        "manifest_path": f"volunteer/manifests/{lease_id}.json",
    }
    if receipt["status"] != "manifest_uploaded":
        entries = _entries(
            value=await redis.execute_command(
                *["SMEMBERS", f"euroeval:worker:results:{lease_id}"]
            )
        )
        if body.get("applicable_identity_suffixes") is not None:
            mutex = await state.acquire_renewable_issue_mutex(
                redis=redis, issue=lease["issue_number"]
            )
            if mutex is None:
                raise HTTPException(503, "Issue is busy.")
            try:
                await mutex.assert_owned()
                require_lease_ownership(
                    issue=await github.get_issue(number=lease["issue_number"]),
                    lease=lease,
                )
                await accept_applicable_scope(
                    redis=redis, lease=lease, value=body["applicable_identity_suffixes"]
                )
            finally:
                await mutex.release()
        applicable = lease.get("applicable_identity_suffixes")
        if applicable is None:
            matched = validate_result_scope(entries=entries, lease=lease)
            reused_records: list[dict[str, object]] = []
        else:
            matched, reused_records = await _validate_applicable_scope(
                request=request, lease=lease, entries=entries, applicable=applicable
            )
        receipt.update(
            entries=entries,
            reused_results=reused_records,
            matched_identity_suffixes=matched,
            status="validating",
        )
        await redis.set(name=key, value=_json(value=receipt), ex=_RETENTION)
        issue = await github.get_issue(number=lease["issue_number"])
        require_lease_ownership(issue=issue, lease=lease)
        manifest = {
            "protocol_version": PROTOCOL_VERSION,
            "submission_id": receipt["submission_id"],
            "issue_number": lease["issue_number"],
            "verified_contributor": identity["contributor"],
            "model": {"id": lease["model_id"], "revision": lease["model_revision"]},
            "language": lease["language"],
            "model_type": lease["model_type"],
            "language_group": lease["expected_scope"]["language_group"],
            "euroeval_version": lease["euroeval_version"],
            "worker_version": lease["worker_version"],
            "image_digest": lease["image_digest"],
            "image_digest_provenance": (
                "unattested"
                if lease["image_digest"] == "unattested"
                else "configured-required-not-runtime-attested"
            ),
            "gpu_memory_utilisation": lease["gpu_memory_utilisation"],
            "selected_gpu_index": lease["selected_gpu_index"],
            "selected_gpu_uuid": lease["selected_gpu_uuid"],
            "expected_scope": {
                key: value
                for key, value in lease["expected_scope"].items()
                if key
                not in {
                    "original_identity_suffix_sets",
                    "covered_identity_suffixes",
                    "covered_records",
                }
            },
            "applicable_identity_suffixes": lease.get("applicable_identity_suffixes"),
            "canonical_covered_identity_suffixes": [],
            "matched_identity_suffixes": receipt["matched_identity_suffixes"],
            "contamination_canary": lease.get("contamination_canary"),
            "results": entries,
            "reused_results": reused_records,
            "contributors": list(
                dict.fromkeys(
                    [
                        identity["contributor"],
                        *[
                            record["verified_contributor"]
                            for record in reused_records
                            if isinstance(record.get("verified_contributor"), str)
                        ],
                    ]
                )
            ),
            "automated_checks": {
                "result_count": len(entries) + len(reused_records),
                "identities_unique": True,
                "failed_instances": sum(entry.get("failed", 0) for entry in entries)
                + sum(t.cast(int, entry.get("failed", 0)) for entry in reused_records),
                "warnings": list(
                    dict.fromkeys(
                        [
                            *lease["expected_scope"]["warnings"],
                            *(
                                warning
                                for entry in entries
                                for warning in entry.get("warnings", [])
                            ),
                        ]
                    )
                ),
            },
            "created_at": datetime.now(tz=UTC)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z"),
            "issue_state": issue["state"],
        }
        receipt["manifest"] = _json(value=manifest)
        # Re-read trusted coverage immediately before persisting the manifest. A
        # previously cached narrowing may have been rejected since validation.
        if applicable is not None:
            matched, reused_records = await _validate_applicable_scope(
                request=request, lease=lease, entries=entries, applicable=applicable
            )
            manifest["matched_identity_suffixes"] = matched
            manifest["reused_results"] = reused_records
            manifest["contributors"] = list(
                dict.fromkeys(
                    [
                        identity["contributor"],
                        *[
                            record["verified_contributor"]
                            for record in reused_records
                            if isinstance(record.get("verified_contributor"), str)
                        ],
                    ]
                )
            )
            manifest["automated_checks"]["result_count"] = len(entries) + len(
                reused_records
            )
            receipt["reused_results"] = reused_records
            receipt["matched_identity_suffixes"] = matched
        produced = {
            _json(value=json.loads(item["identity"])[1:])
            for item in entries
            if not str(json.loads(item["identity"])[1]).startswith(
                "contamination-canary"
            )
        }
        reused_suffixes = {
            _json(value=json.loads(t.cast(str, item["identity"]))[1:])
            for item in reused_records
        }
        manifest["canonical_covered_identity_suffixes"] = sorted(
            set(receipt["matched_identity_suffixes"]) - produced - reused_suffixes
        )
        if applicable is None:
            for field in (
                "applicable_identity_suffixes",
                "canonical_covered_identity_suffixes",
                "reused_results",
            ):
                manifest.pop(field, None)
        receipt["manifest"] = _json(value=manifest)
        await upload_staging(
            http=get_http(request=request),
            path=receipt["manifest_path"],
            content=receipt["manifest"],
        )
        require_lease_ownership(
            issue=await github.get_issue(number=lease["issue_number"]), lease=lease
        )
        receipt["status"] = "manifest_uploaded"
        await redis.set(name=key, value=_json(value=receipt), ex=_RETENTION)
    _require_unexpired(lease=lease)
    await _finish_review(
        redis=redis, github=github, receipt=receipt, http=get_http(request=request)
    )
    await progress.reconcile_evaluation_progress(
        http=get_http(request=request), redis=redis, identity=identity, lease=lease
    )
    return JSONResponse(
        {
            "protocol_version": PROTOCOL_VERSION,
            "status": "ready",
            "submission_id": receipt["submission_id"],
            "coverage": {
                "language": lease["language"],
                "records": len(receipt["entries"]),
            },
            "manifest_path": receipt["manifest_path"],
        }
    )


def _entries(value: object) -> list[ResultEntry]:
    """Read uploaded set members, rejecting conflicting bytes for one identity.

    Args:
        value:
            Redis result set.

    Returns:
        Distinct uploaded summaries.

    Raises:
        HTTPException:
            If an identity carries conflicting content digests.
    """
    found: dict[str, ResultEntry] = {}
    for member in value if isinstance(value, set) else []:
        try:
            item = t.cast(ResultEntry, json.loads(member))
            if not all(item.get(key) for key in ("digest", "identity", "path")):
                continue
            previous = found.get(item["identity"])
            if previous and previous["digest"] != item["digest"]:
                raise HTTPException(
                    status_code=409,
                    detail="Conflicting results exist for one identity.",
                )
            if previous is None or ("failed" not in previous and "failed" in item):
                found[item["identity"]] = item
        except (ValueError, TypeError, AttributeError):
            continue
    return list(found.values())


async def _finish_review(
    redis: Redis,
    github: GitHub,
    receipt: Receipt,
    http: httpx.AsyncClient,
    retry: bool = False,
) -> None:
    """Fence the signed submission transition and recover label/projection retries.

    Args:
        redis:
            Authoritative progress store.
        github:
            Issue provider.
        http:
            Injected evidence provider client.
        receipt:
            Durable finalisation progress.
        retry (optional):
            Reconcile an already-ready receipt, defaulting to false.

    Raises:
        HTTPException:
            If ownership, language or model identity changed.
    """
    lease = receipt["lease"]
    mutex = await state.acquire_renewable_issue_mutex(
        redis=redis, issue=lease["issue_number"]
    )
    if mutex is None:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "Issue is busy; retry finalisation.",
                "code": "issue_busy",
            },
        )
    try:
        issue = await github.get_issue(number=lease["issue_number"])
        if lease.get("ownership_mode") != "public" and not has_issue_assignee(
            issue=issue, login=lease["contributor"]
        ):
            raise HTTPException(status_code=409, detail="GitHub assignment fence lost.")
        marker = markers.parse_volunteer_marker(body=issue["body"])
        valid = bool(
            marker
            and markers.verify_volunteer_marker(
                issue_number=issue["number"], marker=marker
            )
            and markers.extract_model_id(title=issue["title"], body=issue["body"])
            == lease["model_id"]
            and lease["language"] in markers.selected_languages(body=issue["body"])
        )
        if retry and not valid:
            return
        if not marker or not valid:
            raise HTTPException(
                status_code=409, detail="Issue scope or signed marker changed."
            )
        if not retry:
            require_lease_ownership(issue=issue, lease=lease)
            ours = any(
                item["lease_id"] == lease["lease_id"] for item in marker["leases"]
            )
            submitted = any(
                item["submission_id"] == receipt["submission_id"]
                for item in marker.get("submissions", [])
            )
            if not ours and not submitted:
                raise HTTPException(
                    status_code=409, detail="Submission ownership fence lost."
                )
            if ours:
                await _revalidate_cached_reuse(http=http, lease=lease, receipt=receipt)
                await mutex.assert_owned()
                submission: markers.Submission = {
                    "submission_id": receipt["submission_id"],
                    "language": lease["language"],
                    "manifest_path": receipt["manifest_path"],
                    "submitted_at": datetime.now(tz=UTC)
                    .isoformat(timespec="milliseconds")
                    .replace("+00:00", "Z"),
                    "verified_contributor": lease["contributor"],
                    "result_count": len(receipt["entries"])
                    + len(receipt.get("reused_results", [])),
                    "contributors": list(
                        dict.fromkeys(
                            [
                                lease["contributor"],
                                *[
                                    t.cast(str, item["verified_contributor"])
                                    for item in receipt.get("reused_results", [])
                                ],
                            ]
                        )
                    ),
                    "status": "submitted",
                    "ownership_mode": lease.get("ownership_mode", "assignee"),
                }
                signed = markers.sign_volunteer_marker(
                    issue_number=issue["number"],
                    marker={
                        **marker,
                        "submission": "submitted",
                        "leases": [
                            item
                            for item in marker["leases"]
                            if item["lease_id"] != lease["lease_id"]
                        ],
                        "submissions": [*marker.get("submissions", []), submission],
                    },
                )
                _require_unexpired(lease=lease)
                await mutex.assert_owned()
                await github.patch_issue(
                    number=issue["number"],
                    body=markers.replace_volunteer_marker(
                        body=issue["body"] or "", marker=signed
                    ),
                )
                issue = await github.get_issue(number=issue["number"])
                marker = markers.parse_volunteer_marker(body=issue["body"])
                if (
                    not marker
                    or not markers.verify_volunteer_marker(
                        issue_number=issue["number"], marker=marker
                    )
                    or not any(
                        item["submission_id"] == receipt["submission_id"]
                        for item in marker.get("submissions", [])
                    )
                ):
                    raise HTTPException(
                        status_code=409, detail="GitHub submission fence lost."
                    )
            if lease.get("ownership_mode") != "public" and not has_issue_assignee(
                issue=await github.get_issue(number=lease["issue_number"]),
                login=lease["contributor"],
            ):
                raise HTTPException(
                    status_code=409, detail="GitHub assignment fence lost."
                )
            receipt["status"] = "ready"
            await redis.set(
                name=f"euroeval:worker:finalisation:{lease['lease_id']}",
                value=_json(value=receipt),
                ex=_RETENTION,
            )
            await state.delete_lease(redis=redis, lease=lease)
            issue = await github.get_issue(number=issue["number"])
            marker = markers.parse_volunteer_marker(body=issue["body"])
            if (
                not marker
                or not markers.verify_volunteer_marker(
                    issue_number=issue["number"], marker=marker
                )
                or markers.extract_model_id(title=issue["title"], body=issue["body"])
                != lease["model_id"]
                or lease["language"]
                not in markers.selected_languages(body=issue["body"])
            ):
                raise HTTPException(
                    status_code=409,
                    detail="Issue scope changed before review reconciliation.",
                )
        await mutex.assert_owned()
        label = os.getenv("COMMUNITY_REVIEW_LABEL") or "community-review-ready"
        complete = markers.is_ready_for_review(
            marker=marker, selected=markers.selected_languages(body=issue["body"])
        )
        labelled = any(item.get("name") == label for item in issue.get("labels", []))
        if complete and not labelled:
            await github.add_issue_label(number=issue["number"], label=label)
        if not complete and labelled:
            await github.remove_issue_label(number=issue["number"], label=label)
        if lease.get("ownership_mode") == "public":
            fresh = await github.get_issue(number=issue["number"])
            current = markers.parse_volunteer_marker(body=fresh["body"])
            if current and markers.verify_volunteer_marker(
                issue_number=fresh["number"], marker=current
            ):
                await github.reconcile_public_assignments(
                    redis=redis,
                    issue=fresh,
                    marker=current,
                    assert_owned=mutex.assert_owned,
                )
    finally:
        await mutex.release()


def _json(value: object) -> str:
    """Encode persisted UTF-8 JSON without nonfinite values or incidental whitespace.

    Args:
        value:
            JSON-compatible data.

    Returns:
        Compact JSON text.
    """
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _require_unexpired(lease: Lease) -> None:
    """Reject an expired lease before staging or mutating signed submission state.

    Args:
        lease:
            Original coordinator-issued lease.

    Raises:
        HTTPException:
            If the original expiry has passed.
    """
    if markers.timestamp(value=lease["expires_at"]) <= time.time() * 1000:
        raise HTTPException(status_code=409, detail="Lease has expired.")


async def _revalidate_cached_reuse(
    *, http: httpx.AsyncClient, lease: Lease, receipt: Receipt
) -> None:
    """Recheck cached source evidence inside the final submission fence.

    Args:
        http: Injected evidence provider client.
        lease: Owned submission lease.
        receipt: Immutable manifest receipt and original producer references.

    Raises:
        HTTPException: If exact source references or required coverage changed.
    """
    plan = lease.get("applicable_identity_suffixes")
    if not plan:
        return
    produced = {
        _json(value=json.loads(entry["identity"])[1:]) for entry in receipt["entries"]
    }
    missing = set(plan) - produced
    if not missing:
        return
    scope = expected_scope(
        euroeval_version=lease["euroeval_version"],
        model_type=lease["model_type"],
        language=lease["language"],
    )
    coverage = await narrow_coverage(
        http=http,
        scope=scope,
        model_id=lease["model_id"],
        revision="main",
        requested_version=lease["euroeval_version"],
    )
    verified = {
        (
            item.get("path"),
            item.get("digest"),
            item.get("identity"),
            item.get("source_submission"),
        )
        for item in coverage["covered_records"]
    }
    cached = {
        (
            item.get("path"),
            item.get("digest"),
            item.get("identity"),
            item.get("source_submission"),
        )
        for item in receipt.get("reused_results", [])
    }
    if (
        not missing <= set(coverage["covered_identity_suffixes"])
        or not cached <= verified
    ):
        raise HTTPException(
            409, "Cached reusable evidence changed; submission remains staged."
        )


async def _validate_applicable_scope(
    *, request: Request, lease: Lease, entries: list[ResultEntry], applicable: object
) -> tuple[list[str], list[dict[str, object]]]:
    """Validate complete ordinary coverage and the current submission's canary.

    Args:
        request: Authenticated finalisation request.
        lease: Producing lease.
        entries: Newly produced exact result references.
        applicable: Selected full ordinary plan.

    Returns:
        Complete ordinary plan and reused staged references with original provenance.

    Raises:
        HTTPException: If required coverage, integrity or canary evidence is absent.
    """
    trusted = expected_scope(
        euroeval_version=lease["euroeval_version"],
        model_type=lease["model_type"],
        language=lease["language"],
    )
    if (
        not isinstance(applicable, list)
        or not all(isinstance(item, str) for item in applicable)
        or len(set(applicable)) != len(applicable)
        or not any(
            set(group) == set(applicable)
            for group in trusted["allowed_identity_suffix_sets"]
        )
    ):
        raise HTTPException(422, "Applicable scope is not trusted.")
    coverage = await narrow_coverage(
        http=get_http(request=request),
        scope=trusted,
        model_id=lease["model_id"],
        revision="main",
        requested_version=lease["euroeval_version"],
    )
    actual = set()
    for entry in entries:
        parts = _parts(value=entry["identity"], width=4)
        if parts is None:
            raise HTTPException(422, "Malformed uploaded identity.")
        if not str(parts[1]).startswith("contamination-canary"):
            actual.add(_json(value=parts[1:]))
    if not actual <= set(applicable):
        raise HTTPException(422, "Uploaded work is outside the applicable plan.")
    missing = set(applicable) - actual
    if not missing <= set(coverage["covered_identity_suffixes"]):
        raise HTTPException(409, "Reusable coverage changed; required work remains.")
    synthetic = [
        *entries,
        *(
            {
                "identity": _json(value=[lease["model_id"], *json.loads(suffix)]),
                "digest": "covered",
                "path": "covered",
            }
            for suffix in missing
        ),
    ]
    validate_result_scope(
        entries=t.cast(list[ResultEntry], synthetic),
        lease={
            **lease,
            "expected_scope": {
                "allowed_identity_suffix_sets": [applicable],
                "policy_version": trusted["policy_version"],
                "language_group": trusted["language_group"],
                "warnings": trusted["warnings"],
                "task_groups": trusted["task_groups"],
            },
        },
    )
    reusable = {}
    for record in coverage["covered_records"]:
        suffix = _json(value=json.loads(t.cast(str, record["identity"]))[1:])
        if suffix in missing:
            reusable.setdefault(suffix, record)
    reused = list(reusable.values())
    return list(applicable), reused


def _parts(value: str, width: int) -> list[object] | None:
    """Parse a compact canonical identity with strictly nullable boolean flags.

    Args:
        value:
            Encoded identity or suffix.
        width:
            Expected tuple length.

    Returns:
        Valid tuple, or none.
    """
    try:
        parts: object = json.loads(value)
        if (
            isinstance(parts, list)
            and len(parts) == width
            and all(isinstance(item, str) for item in parts[:-2])
            and all(item is None or isinstance(item, bool) for item in parts[-2:])
            and _json(value=parts) == value
        ):
            return parts
    except (ValueError, TypeError):
        pass
    return None


def validate_result_scope(entries: list[ResultEntry], lease: Lease) -> list[str]:
    """Require an entire trusted remaining scope plus exactly its required canary.

    Args:
        entries:
            Distinct uploaded result identities.
        lease:
            Coordinator-issued scope and immutable model identity.

    Returns:
        Matching ordinary identity suffixes.

    Raises:
        HTTPException:
            If the trusted scope is invalid or uploaded work is incomplete.
    """
    scope = lease["expected_scope"]
    if ("allowed_identity_suffix_sets" in scope) == ("identity_suffixes" in scope):
        raise HTTPException(
            status_code=503, detail="Lease has no trusted expected scope."
        )
    allowed = scope.get(
        "allowed_identity_suffix_sets", [scope.get("identity_suffixes", [])]
    )
    if not _alternatives(value=allowed):
        raise HTTPException(
            status_code=503, detail="Lease has invalid scope alternatives."
        )
    if scope.get("original_identity_suffix_sets"):
        original = scope["original_identity_suffix_sets"]
        trusted = expected_scope(
            euroeval_version=lease["euroeval_version"],
            model_type=lease["model_type"],
            language=lease["language"],
        )
        covered = scope.get("covered_identity_suffixes", [])
        narrowed = {frozenset(items) - frozenset(covered) for items in original}
        if (
            not _alternatives(value=original)
            or {frozenset(items) for items in original}
            != {frozenset(items) for items in trusted["allowed_identity_suffix_sets"]}
            or len(set(covered)) != len(covered)
            or not set(covered) <= set(item for items in original for item in items)
            or any(set(items) <= set(covered) for items in original)
            or {frozenset(items) for items in allowed} != narrowed
        ):
            raise HTTPException(
                status_code=503, detail="Narrowed scope does not match trusted policy."
            )
    actual: list[str] = []
    canaries = 0
    for entry in entries:
        parts = _parts(value=entry["identity"], width=4)
        if parts is None or parts[0] != lease["model_id"]:
            raise HTTPException(
                status_code=422, detail="Uploaded identity does not match its lease."
            )
        if (
            str(parts[1]).startswith("contamination-canary-")
            or parts[1] == "contamination-canary"
        ):
            canaries += 1
        else:
            actual.append(_json(value=parts[1:]))
    required = lease.get("contamination_canary", {}).get("status") == "required"
    matched = next(
        (
            items
            for items in allowed
            if len(items) == len(actual) and set(items) == set(actual)
        ),
        None,
    )
    if len(set(actual)) != len(actual) or canaries != int(required) or matched is None:
        raise HTTPException(
            status_code=422, detail="Uploaded results do not match the expected scope."
        )
    return matched[:]


def _alternatives(value: object) -> t.TypeGuard[list[list[str]]]:
    """Validate nonempty, distinct canonical alternatives without coercing flags.

    Args:
        value:
            Persisted alternatives.

    Returns:
        Whether every alternative is canonical and unique.
    """
    return (
        isinstance(value, list)
        and bool(value)
        and all(
            isinstance(items, list)
            and bool(items)
            and all(
                isinstance(item, str) and _parts(value=item, width=3) is not None
                for item in items
            )
            and len(set(items)) == len(items)
            for items in value
        )
        and len({frozenset(items) for items in value}) == len(value)
    )
