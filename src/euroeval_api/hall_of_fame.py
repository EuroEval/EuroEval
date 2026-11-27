"""Public contributor rankings and volunteer evaluation queue projection."""

from __future__ import annotations

import hashlib
import os
import time

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from .auth import enforce_rate_limit
from .dependencies import get_http, get_redis
from .markers import (
    TITLE_PREFIX,
    extract_model_id,
    parse_volunteer_marker,
    selected_languages,
    timestamp,
    verify_volunteer_marker,
)

router = APIRouter()


@router.get("/api/hall-of-fame")
async def hall_of_fame(request: Request, projection: str | None = None) -> JSONResponse:
    """Return public contributor credits or a bounded live queue projection.

    Args:
        request: Incoming request.
        projection (optional): Selects the live queue instead of historical credits.

    Returns:
        Public leaderboard data with cache policy.

    Raises:
        HTTPException: If rate limiting or GitHub retrieval fails.
    """
    try:
        redis = await get_redis(request=request)
        identity = hashlib.sha256(_client_ip(request=request).encode()).hexdigest()
        await enforce_rate_limit(
            redis=redis,
            key=f"euroeval:public:hall-of-fame:{identity}",
            limit=60,
            window_seconds=60,
        )
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(
            status_code=503, detail="Rate limiter unavailable"
        ) from error

    headers = {"Cache-Control": "public, max-age=60"}
    try:
        issues = await _issues(http=get_http(request=request))
        contributors: dict[str, dict[str, object]] = {}
        if projection == "queue":
            return JSONResponse({"queue": _queue(issues=issues)}, headers=headers)
        if projection is not None:
            raise HTTPException(status_code=400, detail="Invalid projection")
        for issue in issues:
            title = _string(issue.get("title"))
            body = _string(issue.get("body"))
            if not title.startswith(TITLE_PREFIX):
                continue
            marker = parse_volunteer_marker(body=body)
            if marker is not None and verify_volunteer_marker(
                issue_number=_number(issue.get("number")), marker=marker
            ):
                for submission in marker.get("submissions", []):
                    if submission["status"] in ("submitted", "accepted"):
                        _credit(
                            contributors=contributors,
                            login=submission["verified_contributor"],
                            avatar=None,
                        )
            assignee = issue.get("assignee")
            if isinstance(assignee, dict):
                _credit(
                    contributors=contributors,
                    login=_string(assignee.get("login")),
                    avatar=_string(assignee.get("avatar_url")),
                )
        return JSONResponse(
            {
                "contributors": sorted(
                    (
                        value
                        for key, value in contributors.items()
                        if key != "aattrupdan"
                    ),
                    key=lambda value: (
                        -(value["count"] if isinstance(value["count"], int) else 0),
                        str(value["login"]).lower(),
                    ),
                )
            },
            headers=headers,
        )
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=503, detail="GitHub unavailable") from error


def _client_ip(request: Request) -> str:
    """Return the middleware-validated peer identity."""
    return str(request.scope.get("client", ("unknown", 0))[0])


def _credit(
    contributors: dict[str, dict[str, object]], login: str, avatar: str | None
) -> None:
    """Accumulate one case-insensitive public issue credit."""
    key = login.lower()
    if not key or key == "aattrupdan":
        return
    if key not in contributors:
        contributors[key] = {"login": login, "avatar_url": avatar, "count": 0}
    count = contributors[key]["count"]
    contributors[key]["count"] = count + 1 if isinstance(count, int) else 1


async def _issues(http: httpx.AsyncClient) -> list[dict[str, object]]:
    """Read all open evaluation issues with GitHub's paginated safe GET.

    Args:
        http: Shared outbound HTTP client.

    Returns:
        Raw issue objects from at most ten pages.

    Raises:
        ValueError: If GitHub returns an unexpected response shape.
    """
    token = os.environ.get("GITHUB_TOKEN")
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    result: list[dict[str, object]] = []
    for page in range(1, 11):
        response = await http.get(
            "https://api.github.com/repos/EuroEval/EuroEval/issues",
            params={"state": "open", "per_page": 100, "page": page},
            headers=headers,
            timeout=15,
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, list):
            raise ValueError("Unexpected GitHub issue response")
        result.extend(item for item in payload if isinstance(item, dict))
        if len(payload) < 100:
            break
    return result


def _number(value: object) -> int:
    """Return an integer issue number or zero."""
    return value if isinstance(value, int) else 0


def _queue(issues: list[dict[str, object]]) -> list[dict[str, object]]:
    """Project only signed public live work into the public queue.

    Args:
        issues: Raw GitHub issue objects.

    Returns:
        Public queue entries.
    """
    queue: list[dict[str, object]] = []
    now = time.time() * 1000
    for issue in issues:
        number = _number(issue.get("number"))
        marker = parse_volunteer_marker(body=_string(issue.get("body")))
        if marker is None or not verify_volunteer_marker(
            issue_number=number, marker=marker
        ):
            continue
        selected = selected_languages(body=_string(issue.get("body")))
        submitted = {
            item["language"]
            for item in marker.get("submissions", [])
            if item["status"] in ("submitted", "accepted")
        }
        leases = [
            lease
            for lease in marker["leases"]
            if timestamp(value=lease["expires_at"]) > now
            and lease.get("ownership_mode") == "public"
        ]
        if not leases:
            continue
        queue.append(
            {
                "number": number,
                "title": _string(issue.get("title")),
                "model_id": extract_model_id(
                    title=_string(issue.get("title")), body=_string(issue.get("body"))
                ),
                "all_languages_complete": bool(selected)
                and all(language in submitted for language in selected),
                "contributors": sorted({lease["contributor"] for lease in leases}),
            }
        )
    return queue


def _string(value: object) -> str:
    """Return a string-valued GitHub field or an empty string."""
    return value if isinstance(value, str) else ""
