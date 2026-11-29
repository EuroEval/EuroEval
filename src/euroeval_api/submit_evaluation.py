"""Submit model evaluation requests to the public GitHub queue."""

from __future__ import annotations

import os
import re
import time

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from redis.asyncio import Redis

from .dependencies import (
    fetch_with_retry,
    get_evaluated_models,
    get_http,
    get_redis,
    read_json,
)

router = APIRouter()
_RATE_LIMIT = 60
_RATE_WINDOW_SECONDS = 3600
_RATE_LIMIT_SCRIPT = """
local previous = tonumber(redis.call('GET', KEYS[1]) or '0')
local current = tonumber(redis.call('GET', KEYS[2]) or '0')
local elapsed = tonumber(ARGV[1])
local limit = tonumber(ARGV[2])
local weighted = math.floor(previous * (1 - elapsed / 3600)) + current
if weighted >= limit then return {0, weighted} end
current = redis.call('INCR', KEYS[2])
redis.call('EXPIRE', KEYS[2], 7201)
if redis.call('TTL', KEYS[1]) == -1 then redis.call('EXPIRE', KEYS[1], 7201) end
return {1, weighted}
"""
REPOSITORY = "EuroEval/EuroEval"
LABEL = "model evaluation request"
TITLE_PREFIX = "[MODEL EVALUATION REQUEST]"
LANGUAGE_GROUPS = (
    "Baltic languages (Latvian, Lithuanian)",
    "Finnic languages (Estonian, Finnish)",
    "Romance languages (Catalan, French, Italian, Portuguese, Romanian, Spanish)",
    "Scandinavian languages (Danish, Faroese, Icelandic, Norwegian, Swedish)",
    "Slavic languages (Belarusian, Bulgarian, Bosnian, Croatian, Czech, Polish, "
    "Serbian, Slovak, Slovenian, Ukrainian)",
    "West Germanic languages (Dutch, English, German, Luxembourgish)",
    "Albanian",
    "Greek",
    "Hungarian",
)
MODEL_ID_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+(:[A-Z0-9_]+)?$")


@router.post("/api/submit-evaluation")
async def submit_evaluation(request: Request) -> JSONResponse:
    """Validate a public request and create its GitHub queue issue.

    Returns:
        The submission result or a protocol error.
    """
    origin = request.headers.get("origin")
    if origin and origin not in {"https://euroeval.com", "https://www.euroeval.com"}:
        return _json(403, {"error": "Forbidden"})
    if (
        request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        != "application/json"
    ):
        return _json(415, {"error": "Content-Type must be application/json"})

    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        return _json(500, {"error": "Server is missing GITHUB_TOKEN"})
    redis = await get_redis(request=request)
    ip = request.client.host if request.client else "unknown"
    now = time.time()
    bucket = int(now // _RATE_WINDOW_SECONDS)
    current_key = f"euroeval:submit:{ip}:{bucket}"
    previous_key = f"euroeval:submit:{ip}:{bucket - 1}"
    elapsed = int(now % _RATE_WINDOW_SECONDS)
    allowed, _ = await _submission_rate_limit(
        redis=redis, previous_key=previous_key, current_key=current_key, elapsed=elapsed
    )
    if not allowed:
        return _json(
            429,
            {"error": "Too many submissions. Try again later."},
            {"retry-after": str(max(1, _RATE_WINDOW_SECONDS - elapsed))},
        )

    try:
        payload = await read_json(request, limit=8192)
    except HTTPException as error:
        return _json(
            error.status_code,
            {
                "error": "Invalid JSON"
                if error.status_code == 400
                else str(error.detail)
            },
        )
    model = payload.get("model_id")
    groups = payload.get("language_groups")
    if not isinstance(model, str) or not MODEL_ID_RE.fullmatch(model):
        return _json(
            400,
            {
                "error": "model_id must look like 'org/name' or 'org/name:QUANT' "
                "and use only [A-Za-z0-9._-]."
            },
        )
    if (
        not isinstance(groups, list)
        or not groups
        or any(
            not isinstance(group, str) or group not in LANGUAGE_GROUPS
            for group in groups
        )
    ):
        return _json(
            400,
            {
                "error": "language_groups must be a non-empty list of known "
                "language groups."
            },
        )
    base = model.split(":", 1)[0]
    http = get_http(request)
    hub = await fetch_with_retry(http, f"https://huggingface.co/api/models/{base}")
    try:
        exists = hub.status_code == 200 and not hub.json().get("private", False)
    except (ValueError, AttributeError):
        exists = False
    if not exists:
        return _json(
            422,
            {
                "error": "Model not found on the Hugging Face Hub, or is private. "
                "Public or gated models only."
            },
        )

    try:
        evaluated = get_evaluated_models(request=request)
    except HTTPException:
        return _json(
            503, {"error": "The evaluated-model index is unavailable. Try again later."}
        )
    done = evaluated.get(base, [])
    if not isinstance(done, list):
        return _json(
            503, {"error": "The evaluated-model index is unavailable. Try again later."}
        )
    search = (
        f'repo:{REPOSITORY} is:issue is:open label:"{LABEL}" in:title '
        f'"{TITLE_PREFIX} {base}"'
    )
    github_headers = {
        "authorization": f"Bearer {token}",
        "accept": "application/vnd.github+json",
        "x-github-api-version": "2022-11-28",
    }
    try:
        found = await fetch_with_retry(
            http,
            f"https://api.github.com/search/issues?{httpx.QueryParams({'q': search})}",
            headers=github_headers,
        )
        matches = found.json().get("items", [])
        exact = next(
            (
                item.get("html_url")
                for item in matches
                if item.get("title") == f"{TITLE_PREFIX} {base}"
            ),
            None,
        )
    except (httpx.HTTPError, ValueError, AttributeError):
        return _json(502, {"error": "Failed to create the GitHub issue."})
    if exact:
        return _json(
            409,
            {"error": "This model is already in the evaluation queue.", "url": exact},
        )
    remaining = [group for group in groups if group not in done]
    if not remaining:
        return _json(
            409,
            {
                "error": "This model has already been evaluated on every language "
                "group you requested. See the leaderboards."
            },
        )
    try:
        created = await http.post(
            f"https://api.github.com/repos/{REPOSITORY}/issues",
            headers={**github_headers, "content-type": "application/json"},
            json={
                "title": f"{TITLE_PREFIX} {model}",
                "body": _issue_body(model, remaining),
                "labels": [LABEL],
            },
        )
        if not created.is_success:
            return _json(502, {"error": "Failed to create the GitHub issue."})
        data = created.json()
        return _json(200, {"url": data["html_url"], "number": data["number"]})
    except (httpx.HTTPError, ValueError, KeyError):
        return _json(502, {"error": "Failed to create the GitHub issue."})


def _issue_body(model_id: str, groups: list[str]) -> str:
    checkboxes = "\n".join(
        f"- [{'X' if group in groups else ' '}] {group}" for group in LANGUAGE_GROUPS
    )
    return f"### Model ID\n\n{model_id}\n\n### Evaluation languages\n\n{checkboxes}\n"


def _json(
    status: int, body: dict[str, object], headers: dict[str, str] | None = None
) -> JSONResponse:
    return JSONResponse(
        body,
        status_code=status,
        headers={
            "access-control-allow-origin": "*",
            "access-control-allow-methods": "POST, OPTIONS",
            "access-control-allow-headers": "content-type",
            **(headers or {}),
        },
    )


async def _submission_rate_limit(
    *, redis: Redis, previous_key: str, current_key: str, elapsed: int
) -> tuple[bool, int]:
    """Apply the deployed sliding-window counter atomically.

    Args:
        redis: Native asynchronous Redis client.
        previous_key: Prior hour's deployed counter key.
        current_key: Current hour's deployed counter key.
        elapsed: Seconds elapsed in the current hour.

    Returns:
        Whether this request is admitted and its prior weighted count.
    """
    allowed, count = await redis.eval(
        _RATE_LIMIT_SCRIPT, 2, previous_key, current_key, elapsed, _RATE_LIMIT
    )
    return bool(allowed), int(count)
