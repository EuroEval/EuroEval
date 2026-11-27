"""Worker endpoint for delivering the pinned canary corpus."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from .auth import authenticate, enforce_rate_limit
from .canary import CANARY_CORPUS_REVISION, CANARY_CORPUS_SHA256, fetch_canary_corpus
from .dependencies import (
    PROTOCOL_VERSION,
    get_http,
    get_redis,
    read_json,
    require_protocol,
)
from .leases import require_live_lease

router = APIRouter()


@router.post("/api/worker/canary-corpus")
async def canary_corpus(request: Request) -> JSONResponse:
    """Return the pinned corpus for an eligible live lease.

    Args:
        request: Incoming worker request.

    Returns:
        The protocol response containing corpus JSONL.

    Raises:
        HTTPException: If authentication, protocol, lease, or corpus validation fails.
    """
    try:
        identity = await authenticate(request=request)
        redis = await get_redis(request=request)
        await enforce_rate_limit(
            redis=redis,
            key=f"euroeval:worker:limit:canary-corpus:{identity['hash']}",
            limit=20,
            window_seconds=3600,
        )
        body = await read_json(request=request, limit=64 * 1024)
        require_protocol(body=body)
        values: dict[str, str] = {}
        for field in ("lease_id", "corpus_revision", "corpus_sha256"):
            value = body.get(field)
            if not isinstance(value, str):
                raise HTTPException(status_code=400, detail=f"{field} is required.")
            values[field] = value
        lease = await require_live_lease(
            redis=redis,
            lease_id=values["lease_id"],
            contributor=identity["contributor"],
        )
        instruction = lease.get("contamination_canary")
        if (
            lease.get("model_type") != "generative"
            or not isinstance(instruction, dict)
            or instruction.get("status") != "required"
            or values["corpus_revision"] != CANARY_CORPUS_REVISION
            or values["corpus_sha256"] != CANARY_CORPUS_SHA256
        ):
            raise HTTPException(
                status_code=409, detail="Lease does not require this canary corpus."
            )
        corpus = await fetch_canary_corpus(http=get_http(request=request))
        return JSONResponse(
            status_code=200,
            content={
                "protocol_version": PROTOCOL_VERSION,
                "corpus_revision": CANARY_CORPUS_REVISION,
                "corpus_sha256": CANARY_CORPUS_SHA256,
                "corpus_jsonl": corpus,
            },
            headers={"Cache-Control": "no-store"},
        )
    except HTTPException as error:
        detail = error.detail
        content = detail if isinstance(detail, dict) else {"error": detail}
        return JSONResponse(
            status_code=error.status_code,
            content=content,
            headers={"Cache-Control": "no-store"},
        )
