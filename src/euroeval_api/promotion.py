"""Immutable promotion decisions and fenced submission review transitions."""

from __future__ import annotations

import json
import os
import re
import secrets
import time
import typing as t
from dataclasses import dataclass
from datetime import UTC, datetime

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from upstash_redis.asyncio import Redis

from . import markers, state
from .auth import promotion_secret
from .dependencies import (
    PROTOCOL_VERSION,
    get_http,
    get_redis,
    read_json,
    require_protocol,
)
from .github import GitHub

router = APIRouter()
_TTL = 48 * 3600
_TERMINAL_TTL = 30 * 86400


def _key(number: int, submission_id: str) -> str:
    """Locate the existing Node-compatible reservation key.

    Args:
        number:
            Issue number.
        submission_id:
            Immutable submission identifier.

    Returns:
        Reservation key.
    """
    return f"euroeval:worker:promotion:{number}:{submission_id}"


def _metadata(body: dict[str, object], require_digest: bool = False) -> None:
    """Validate optional immutable decision provenance without conflating null/absent.

    Args:
        body:
            Reviewer evidence.
        require_digest (optional):
            Require a bound digest, defaulting to false.

    Raises:
        HTTPException:
            If provenance is malformed or obsolete nonces are supplied.
    """
    digest = body.get("decision_digest")
    if (require_digest or "decision_digest" in body) and (
        not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
    ):
        raise HTTPException(
            status_code=400, detail="decision_digest must be a SHA256 digest."
        )
    for name in ("reviewer", "decision_reviewer"):
        if name in body and (
            not isinstance(body[name], str) or not t.cast(str, body[name]).strip()
        ):
            raise HTTPException(status_code=400, detail="Reviewer metadata is invalid.")
    created = body.get("decision_created_at")
    if "decision_created_at" in body and (
        not isinstance(created, str)
        or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T.*Z", created)
    ):
        raise HTTPException(
            status_code=400, detail="Original decision timestamp is invalid."
        )
    if ("decision_reviewer" in body) != (
        "decision_created_at" in body
    ) or "decision_nonce" in body:
        raise HTTPException(
            status_code=400,
            detail="Original metadata must be paired; decision_nonce is obsolete.",
        )


async def _request(request: Request) -> dict[str, object]:
    """Authenticate and validate common promotion routing fields.

    Args:
        request:
            Incoming reviewer request.

    Returns:
        Protocol-validated body with an integral issue number.

    Raises:
        HTTPException:
            If common fields are absent or malformed.
    """
    promotion_secret(request=request)
    body = await read_json(request=request, limit=128 * 1024)
    require_protocol(body=body)
    number = body.get("issue_number")
    if (
        isinstance(number, bool)
        or not isinstance(number, int | float)
        or not 1 <= number <= 2**53 - 1
        or int(number) != number
        or not isinstance(body.get("submission_id"), str)
        or not body["submission_id"]
        or body.get("outcome") not in ("accepted", "rejected")
    ):
        raise HTTPException(
            status_code=400,
            detail="issue_number, submission_id and outcome are required.",
        )
    body["issue_number"] = int(number)
    return body


class PromotionPlan(t.TypedDict):
    """Signed review projection and its remaining assignment requirements."""

    marker: markers.VolunteerMarker
    complete: bool
    remove_review_label: bool
    release_contributor: str | None


class PromotionRecord(t.TypedDict):
    """Content digest bound to one canonical result identity and destination."""

    identity: str
    canonical_path: str
    digest: str


def parse_promotion_records(value: object) -> list[PromotionRecord]:
    """Validate canonical paths and unique identity-bound digests.

    Args:
        value:
            Reviewer-supplied record evidence.

    Returns:
        Deterministically ordered, normalised records.

    Raises:
        HTTPException:
            If evidence is malformed, unsafe or duplicates a canonical destination.
    """
    if not isinstance(value, list) or not 1 <= len(value) <= 1024:
        raise HTTPException(
            status_code=400, detail="records must contain 1 to 1024 items."
        )
    result: list[PromotionRecord] = []
    for record in value:
        if not isinstance(record, dict):
            raise HTTPException(status_code=400, detail="Invalid promotion record.")
        identity, path, digest = (
            record.get(name) for name in ("identity", "canonical_path", "digest")
        )
        if (
            not isinstance(identity, str)
            or not 1 <= len(identity) <= 4096
            or not isinstance(path, str)
            or len(path) > 1024
            or "\\" in path
            or len(path.split("/")) != 2
            or any(part in {"", ".", ".."} for part in path.split("/"))
            or any(ord(char) < 32 for char in path)
            or not isinstance(digest, str)
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
        ):
            raise HTTPException(
                status_code=400,
                detail="Promotion records require safe paths and SHA256 digests.",
            )
        try:
            parts: object = json.loads(identity)
        except ValueError:
            parts = None
        if (
            not isinstance(parts, list)
            or len(parts) != 4
            or not all(isinstance(item, str) and item for item in parts[:2])
            or not all(item is None or isinstance(item, bool) for item in parts[2:])
        ):
            raise HTTPException(status_code=400, detail="Invalid promotion identity.")
        split = "val" if parts[2] is True else "test" if parts[2] is False else "none"
        shot = (
            "fewshot"
            if parts[3] is True
            else "zeroshot"
            if parts[3] is False
            else "none"
        )
        expected = (
            f"{parts[0].replace('/', '_')}/{parts[1].replace('/', '_')}"
            f"__{split}__{shot}.json"
        )
        if path != expected:
            raise HTTPException(
                status_code=400, detail="Promotion path does not match its identity."
            )
        result.append({"identity": identity, "canonical_path": path, "digest": digest})
    if len({item["canonical_path"] for item in result}) != len(result):
        raise HTTPException(status_code=409, detail="Promotion paths are not unique.")
    return sorted(result, key=lambda item: item["identity"])


@router.post("/api/worker/promote")
async def promote(request: Request) -> JSONResponse:
    """Commit a reviewer decision only under its immutable reservation and mutex.

    Args:
        request:
            Reviewer decision and canonical publication ownership evidence.

    Returns:
        Confirmed submission outcome and stable decision metadata.

    Raises:
        HTTPException:
            If decision evidence, assignment or signed ownership changes.
    """
    context = await PromotionContext.from_request(request=request, require_digest=True)
    body, records = context.body, context.records
    token = body.get("reservation_token")
    if not isinstance(token, str) or not token:
        raise HTTPException(status_code=400, detail="reservation_token is required.")
    number, submission_id, redis = (
        context.number,
        context.submission_id,
        context.redis,
    )
    reservation = t.cast(
        Reservation | None, await state.redis_get_json(redis=redis, key=context.key())
    )
    if reservation is None or reservation["token"] != token:
        raise HTTPException(
            status_code=409, detail="Promotion reservation is absent or differs."
        )
    context.require_same(existing=reservation, require_digest=True)
    if (
        reservation["outcome"] == "accepted"
        and reservation["status"] != "terminal"
        and any(
            body.get(name) != reservation.get(name)
            for name in ("publication_owner", "publication_bucket")
        )
    ):
        raise HTTPException(
            status_code=409, detail="Publication ownership evidence differs."
        )
    mutex = await state.acquire_renewable_issue_mutex(redis=redis, issue=number)
    if mutex is None:
        raise HTTPException(status_code=409, detail="Issue is busy; retry promotion.")
    github = GitHub(http=get_http(request=request))
    try:
        issue = await github.get_issue(number=number)
        marker = _marker(number=number, body=issue["body"])
        plan = promotion_plan(
            marker=marker,
            selected=markers.selected_languages(body=issue["body"]),
            submission_id=submission_id,
            outcome=reservation["outcome"],
        )
        if reservation[
            "outcome"
        ] == "rejected" and not await state.release_result_reservations(
            redis=redis,
            records=[
                {"identity": item["identity"], "digest": item["digest"]}
                for item in records
            ],
            lease_id=submission_id,
        ):
            raise HTTPException(
                status_code=409,
                detail="Result reservations could not be safely released.",
            )
        signed = markers.sign_volunteer_marker(
            issue_number=number, marker=plan["marker"]
        )
        await mutex.assert_owned()
        await github.patch_issue(
            number=number,
            body=markers.replace_volunteer_marker(
                body=issue["body"] or "", marker=signed
            ),
        )
        fenced_issue = await github.get_issue(number=number)
        fenced = _marker(number=number, body=fenced_issue["body"])
        if not any(
            item["submission_id"] == submission_id
            and item["status"] == reservation["outcome"]
            for item in fenced.get("submissions", [])
        ):
            raise HTTPException(status_code=409, detail="Promotion fence lost.")
        await github.reconcile_public_assignments(
            redis=redis,
            issue=fenced_issue,
            marker=fenced,
            assert_owned=mutex.assert_owned,
        )
        review = os.getenv("COMMUNITY_REVIEW_LABEL") or "community-review-ready"
        results = os.getenv("RESULTS_READY_LABEL") or "results-ready"
        labels = {item.get("name") for item in fenced_issue.get("labels", [])}
        if plan["complete"] and results not in labels:
            await mutex.assert_owned()
            await github.add_issue_label(number=number, label=results)
        await mutex.assert_owned()
        if plan["remove_review_label"]:
            await github.remove_issue_label(number=number, label=review)
        elif review not in labels:
            await github.add_issue_label(number=number, label=review)
        original = next(
            item
            for item in marker.get("submissions", [])
            if item["submission_id"] == submission_id
        )
        if plan["release_contributor"] and original.get("ownership_mode") != "public":
            current = await github.get_issue(number=number)
            login = next(
                (
                    item["login"]
                    for item in current.get("assignees", []) or []
                    if item["login"].lower()
                    == t.cast(str, plan["release_contributor"]).lower()
                ),
                None,
            )
            if login:
                await mutex.assert_owned()
                await github.unassign_issue(number=number, login=login)
                observed = await github.get_issue(number=number)
                if any(
                    item["login"].lower() == login.lower()
                    for item in observed.get("assignees", []) or []
                ):
                    raise HTTPException(
                        status_code=409, detail="Promotion assignment fence lost."
                    )
        terminal = {**reservation, "status": "terminal"}
        expiry = "" if reservation["outcome"] == "accepted" else ", 'EX', ARGV[4]"
        result = await _eval(
            redis=redis,
            key=_key(number=number, submission_id=submission_id),
            script=(
                "local v=redis.call('GET',KEYS[1]); if not v then"
                " return 0 end; local r=cjson.decode(v); if "
                "r.token~=ARGV[2] or r.decision_digest~=ARGV[3] "
                "then return 0 end; if r.status=='terminal' then "
                "return 1 end; redis.call('SET',KEYS[1],ARGV[1]"
            )
            + expiry
            + "); return 1",
            args=[
                _json(value=terminal),
                token,
                t.cast(str, body["decision_digest"]),
                str(_TERMINAL_TTL),
            ],
        )
        if result != "1":
            raise HTTPException(
                status_code=409, detail="Promotion reservation was replaced."
            )
        return JSONResponse(
            {
                "protocol_version": PROTOCOL_VERSION,
                "status": reservation["outcome"],
                "submission_id": submission_id,
                "decision_reviewer": reservation["decision_reviewer"],
                "decision_created_at": reservation["decision_created_at"],
                "complete": plan["complete"],
                "decision_digest": body["decision_digest"],
            }
        )
    finally:
        await mutex.release()


async def _eval(redis: Redis, key: str, script: str, args: list[str]) -> str:
    """Execute one atomic promotion transition without replaying ambiguous writes.

    Args:
        redis:
            Official Redis client.
        key:
            Reservation key.
        script:
            Single-key Lua transition.
        args:
            Transition evidence.

    Returns:
        Redis transition result.
    """
    return str(await redis.execute(command=["EVAL", script, "1", key, *args]))


def _json(value: object) -> str:
    """Encode durable reviewer metadata as compact UTF-8 JSON.

    Args:
        value:
            JSON-compatible evidence.

    Returns:
        Compact JSON text.
    """
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _marker(number: int, body: str | None) -> markers.VolunteerMarker:
    """Require issue-bound signed review evidence.

    Args:
        number:
            Issue identity.
        body:
            Observed issue body.

    Returns:
        Verified issue marker.

    Raises:
        HTTPException:
            If the marker is absent, unsigned or malformed.
    """
    marker = markers.parse_volunteer_marker(body=body)
    if not marker or not markers.verify_volunteer_marker(
        issue_number=number, marker=marker
    ):
        raise HTTPException(
            status_code=409, detail="Issue ownership marker is missing or unsigned."
        )
    return marker


def promotion_plan(
    marker: markers.VolunteerMarker,
    selected: list[str],
    submission_id: str,
    outcome: t.Literal["accepted", "rejected"],
    now: float | None = None,
) -> PromotionPlan:
    """Project one terminal decision without losing other scopes or retained credit.

    Args:
        marker:
            Verified issue marker.
        selected:
            Languages requested by the issue.
        submission_id:
            Submission being reviewed.
        outcome:
            Terminal reviewer decision.
        now (optional):
            Unix milliseconds, defaulting to the current time.

    Returns:
        Signed-marker contents and necessary assignment/label changes.

    Raises:
        HTTPException:
            If the submission is absent or already has a different outcome.
    """
    current = next(
        (
            item
            for item in marker.get("submissions", [])
            if item["submission_id"] == submission_id
        ),
        None,
    )
    if current is None:
        raise HTTPException(
            status_code=404, detail="Submission is not present on this issue."
        )
    if current["status"] not in {"submitted", outcome}:
        raise HTTPException(
            status_code=409, detail="Submission has a different terminal outcome."
        )
    clock = time.time() * 1000 if now is None else now
    submissions: list[markers.Submission] = [
        {**item, "status": outcome} if item["submission_id"] == submission_id else item
        for item in marker.get("submissions", [])
    ]
    accepted = {
        item["language"] for item in submissions if item["status"] == "accepted"
    }
    complete = (
        bool(selected) and len(selected) == len(accepted) and set(selected) == accepted
    )
    active = any(
        markers.timestamp(value=item["expires_at"]) > clock for item in marker["leases"]
    )
    submitted = any(item["status"] == "submitted" for item in submissions)
    status_value = (
        "accepted"
        if complete
        else "submitted"
        if submitted
        else "active"
        if active
        else "rejected"
        if outcome == "rejected"
        else "active"
    )
    updated: markers.VolunteerMarker = {
        **marker,
        "submission": status_value,
        "submissions": submissions,
        "completed_languages": sorted(accepted),
    }
    target = current["verified_contributor"].lower()
    retained = any(
        markers.timestamp(value=item["expires_at"]) > clock
        and item["contributor"].lower() == target
        for item in marker["leases"]
    ) or any(
        item["status"] in {"submitted", "accepted"}
        and item["verified_contributor"].lower() == target
        for item in submissions
    )
    return {
        "marker": updated,
        "complete": complete,
        "remove_review_label": not markers.is_ready_for_review(
            marker=updated, selected=selected
        ),
        "release_contributor": current["verified_contributor"]
        if outcome == "rejected" and not retained
        else None,
    }


@router.post("/api/worker/promotion-lock")
@router.post("/api/worker/promotion-reserve")
async def reserve(request: Request) -> JSONResponse:
    """Reserve, renew or bind a promotion without rewriting its original decision.

    Args:
        request:
            Authenticated reviewer request.

    Returns:
        Reservation token and stable decision metadata.

    Raises:
        HTTPException:
            If evidence, immutable binding or issue ownership conflicts.
    """
    context = await PromotionContext.from_request(request=request, require_digest=False)
    body, records = context.body, context.records
    number, submission_id, redis = (
        context.number,
        context.submission_id,
        context.redis,
    )
    outcome = t.cast(t.Literal["accepted", "rejected"], body["outcome"])
    mutex = await state.acquire_renewable_issue_mutex(redis=redis, issue=number)
    if mutex is None:
        raise HTTPException(status_code=409, detail="Issue is busy; retry reservation.")
    try:
        issue = await GitHub(http=get_http(request=request)).get_issue(number=number)
        marker = _marker(number=number, body=issue["body"])
        current = next(
            (
                item
                for item in marker.get("submissions", [])
                if item["submission_id"] == submission_id
            ),
            None,
        )
        if current is None:
            raise HTTPException(
                status_code=404, detail="Submission is not present on this issue."
            )
        if current["status"] not in {"submitted", outcome}:
            raise HTTPException(
                status_code=409, detail="Submission has a different terminal outcome."
            )
        key = _key(number=number, submission_id=submission_id)
        existing = t.cast(
            Reservation | None, await state.redis_get_json(redis=redis, key=key)
        )
        if outcome == "accepted" and (not existing or existing["status"] != "terminal"):
            owner = body.get("publication_owner")
            if (
                body.get("publication_bucket")
                != (os.getenv("HF_RESULTS_BUCKET") or "EuroEval/results")
                or not isinstance(owner, str)
                or not re.fullmatch(r"[A-Za-z0-9_-]{24,256}", owner)
            ):
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Accepted promotions require publication ownership evidence."
                    ),
                )
        if (
            "reservation_token" not in body
            and "reviewer" not in body
            and not (
                "decision_digest" in body and (existing or "decision_reviewer" in body)
            )
        ):
            raise HTTPException(
                status_code=400,
                detail="Reviewer or original decision metadata is required.",
            )
        if existing:
            context.require_same(existing=existing, require_digest=False)
            if (
                "reservation_token" in body
                and body["reservation_token"] != existing["token"]
            ):
                raise HTTPException(
                    status_code=409, detail="Promotion reservation token differs."
                )
            stable = existing.copy()
            stable["decision_reviewer"] = (
                existing.get("decision_reviewer")
                or str(body.get("reviewer") or "legacy").strip()
            )
            stable["decision_created_at"] = (
                existing.get("decision_created_at") or _now()
            )
            if stable["status"] == "terminal":
                return _receipt(
                    reservation=stable,
                    status_code=200,
                    digest=stable.get("decision_digest"),
                )
            if outcome == "accepted":
                stable.update(
                    publication_owner=t.cast(str, body["publication_owner"]),
                    publication_bucket=t.cast(str, body["publication_bucket"]),
                )
            await mutex.assert_owned()
            await _store(redis=redis, reservation=stable, fresh=False)
            digest = body.get("decision_digest")
            if isinstance(digest, str):
                result = await _eval(
                    redis=redis,
                    key=key,
                    script=(
                        "local v=redis.call('GET',KEYS[1]); if not v then"
                        " return 'expired' end; local r=cjson.decode(v); "
                        "if r.token~=ARGV[1] then return 'expired' end; "
                        "if r.decision_digest and "
                        "r.decision_digest~=ARGV[2] then return "
                        "'mismatch' end; if r.status=='terminal' then "
                        "return 'bound' end; if r.status~='reserved' then"
                        " return 'expired' end; "
                        "r.decision_digest=ARGV[2]; redis.call('SET',KEYS"
                        "[1],cjson.encode(r),'EX',ARGV[3]); return "
                        "'bound'"
                    ),
                    args=[stable["token"], digest, str(_TTL)],
                )
                if result != "bound":
                    raise HTTPException(
                        status_code=409, detail="Decision binding expired or differs."
                    )
            return _receipt(
                reservation=stable,
                status_code=200,
                digest=t.cast(str | None, digest or stable.get("decision_digest")),
            )
        if "reservation_token" in body:
            raise HTTPException(
                status_code=409, detail="Promotion reservation is absent."
            )
        if "decision_digest" in body and "decision_reviewer" not in body:
            raise HTTPException(
                status_code=409,
                detail="Original decision metadata is required for recovery.",
            )
        reservation: Reservation = {
            "issue_number": number,
            "submission_id": submission_id,
            "outcome": outcome,
            "records": records,
            "token": secrets.token_urlsafe(nbytes=32),
            "decision_reviewer": str(
                body.get("decision_reviewer", body.get("reviewer", ""))
            ).strip(),
            "decision_created_at": str(body.get("decision_created_at") or _now()),
            "status": "reserved",
        }
        if "decision_digest" in body:
            reservation["decision_digest"] = t.cast(str, body["decision_digest"])
        if outcome == "accepted":
            reservation.update(
                publication_owner=t.cast(str, body["publication_owner"]),
                publication_bucket=t.cast(str, body["publication_bucket"]),
            )
        await mutex.assert_owned()
        await _store(redis=redis, reservation=reservation, fresh=True)
        return _receipt(
            reservation=reservation,
            status_code=201,
            digest=reservation.get("decision_digest"),
        )
    finally:
        await mutex.release()


def _now() -> str:
    """Return a UTC decision timestamp in the existing millisecond wire format.

    Returns:
        UTC ISO timestamp.
    """
    return (
        datetime.now(tz=UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    )


@router.post("/api/worker/promotion-status")
async def status(request: Request) -> JSONResponse:
    """Observe an exact bound decision without extending or mutating authority.

    Args:
        request:
            Authenticated decision evidence.

    Returns:
        Absent, reserved or terminal status without a reservation token.

    Raises:
        HTTPException:
            If the persisted decision differs from the supplied evidence.
    """
    context = await PromotionContext.from_request(request=request, require_digest=True)
    existing = t.cast(
        Reservation | None,
        await state.redis_get_json(redis=context.redis, key=context.key()),
    )
    if existing is None:
        return JSONResponse({"protocol_version": PROTOCOL_VERSION, "status": "absent"})
    context.require_same(existing=existing, require_digest=True)
    if existing["status"] not in {"reserved", "terminal"}:
        raise HTTPException(
            status_code=409, detail="Promotion reservation evidence differs."
        )
    return JSONResponse(
        {
            "protocol_version": PROTOCOL_VERSION,
            "status": existing["status"],
            "decision_digest": existing["decision_digest"],
        }
    )


class Reservation(t.TypedDict):
    """Durable reviewer metadata and immutable decision binding."""

    issue_number: int
    submission_id: str
    outcome: t.Literal["accepted", "rejected"]
    records: list[PromotionRecord]
    token: str
    decision_reviewer: str
    decision_created_at: str
    status: t.Literal["reserved", "terminal"]
    decision_digest: t.NotRequired[str]
    publication_owner: t.NotRequired[str]
    publication_bucket: t.NotRequired[str]


@dataclass
class PromotionContext:
    """Validated request evidence shared by promotion route transitions."""

    body: dict[str, object]
    records: list[PromotionRecord]
    redis: Redis
    number: int
    submission_id: str

    @classmethod
    async def from_request(
        cls, request: Request, *, require_digest: bool
    ) -> PromotionContext:
        """Parse common evidence and acquire the authoritative Redis client.

        Args:
            request:
                Authenticated reviewer request.
            require_digest:
                Whether the decision digest must already be bound.

        Returns:
            Validated request context.
        """
        body = await _request(request=request)
        _metadata(body=body, require_digest=require_digest)
        return cls(
            body=body,
            records=parse_promotion_records(value=body.get("records")),
            redis=await get_redis(request=request),
            number=t.cast(int, body["issue_number"]),
            submission_id=t.cast(str, body["submission_id"]),
        )

    def key(self) -> str:
        """Return the key for this submission's durable reservation."""
        return _key(number=self.number, submission_id=self.submission_id)

    def require_same(self, existing: Reservation, *, require_digest: bool) -> None:
        """Reject evidence that differs from the immutable reservation.

        Args:
            existing:
                Persisted reservation.
            require_digest:
                Whether an unbound digest is unacceptable.
        """
        _same(
            existing=existing,
            body=self.body,
            records=self.records,
            require_digest=require_digest,
        )


def _same(
    existing: Reservation,
    body: dict[str, object],
    records: list[PromotionRecord],
    require_digest: bool,
) -> None:
    """Require matching immutable decision evidence independent of client ordering.

    Args:
        existing:
            Durable reservation.
        body:
            Requested decision.
        records:
            Validated records.
        require_digest:
            Whether an unbound decision is unacceptable.

    Raises:
        HTTPException:
            If any immutable field differs.
    """
    if (
        any(
            existing[name] != body.get(name)
            for name in ("issue_number", "submission_id", "outcome")
        )
        or parse_promotion_records(value=existing["records"]) != records
        or (
            (
                require_digest
                or "decision_digest" in existing
                or existing["status"] == "terminal"
            )
            and existing.get("decision_digest") != body.get("decision_digest")
        )
    ):
        raise HTTPException(
            status_code=409, detail="Promotion reservation evidence differs."
        )


def _receipt(
    reservation: Reservation, status_code: int, digest: str | None
) -> JSONResponse:
    """Return stable reviewer metadata without inventing a new decision timestamp.

    Args:
        reservation:
            Stable reservation.
        status_code:
            Created or existing response status.
        digest:
            Optional bound digest.

    Returns:
        Private reviewer reservation receipt.
    """
    content: dict[str, object] = {
        "protocol_version": PROTOCOL_VERSION,
        "status": reservation["status"],
        "token": reservation["token"],
        "decision_reviewer": reservation["decision_reviewer"],
        "decision_created_at": reservation["decision_created_at"],
        "expires_in": _TERMINAL_TTL if reservation["status"] == "terminal" else _TTL,
    }
    if digest is not None:
        content["decision_digest"] = digest
    return JSONResponse(status_code=status_code, content=content)


async def _store(redis: Redis, reservation: Reservation, fresh: bool) -> None:
    """Reserve accepted evidence atomically, retaining terminal or competing bindings.

    Args:
        redis:
            Authoritative reservation store.
        reservation:
            Proposed stable metadata.
        fresh:
            Require absent state for a new rejected reservation.

    Raises:
        HTTPException:
            If another owner or conflicting evidence won the reservation.
    """
    key = _key(
        number=reservation["issue_number"], submission_id=reservation["submission_id"]
    )
    if reservation["outcome"] == "rejected":
        if not await redis.set(
            key=key, value=_json(value=reservation), ex=_TTL, nx=fresh
        ):
            raise HTTPException(
                status_code=409, detail="Concurrent promotion reservation won."
            )
        return
    script = (
        "local v=redis.call('GET',KEYS[1]); local "
        "n=cjson.decode(ARGV[1]); if v then local "
        "r=cjson.decode(v); if r.token~=ARGV[2] then "
        "return 'busy' end; if "
        "r.decision_digest~=n.decision_digest or "
        "#r.records~=#n.records then return 'conflict' "
        "end; local found={}; for _,x in "
        "ipairs(r.records) do found[x.identity]=x end; "
        "for _,x in ipairs(n.records) do local "
        "y=found[x.identity]; if not y or "
        "y.digest~=x.digest or "
        "y.canonical_path~=x.canonical_path then return "
        "'conflict' end end; if r.status=='terminal' then"
        " return 'reserved' end end; "
        "redis.call('SET',KEYS[1],ARGV[1],'EX',ARGV[3]); "
        "return 'reserved'"
    )
    result = await _eval(
        redis=redis,
        key=key,
        script=script,
        args=[_json(value=reservation), reservation["token"], str(_TTL)],
    )
    if result != "reserved":
        raise HTTPException(
            status_code=409, detail="Promotion is busy or has conflicting content."
        )
