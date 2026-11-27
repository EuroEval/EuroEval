"""Historical contributor credit and signed live evaluation queue projections."""

import hashlib
import os
import re
import time
import typing as t
from urllib.parse import quote

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from . import markers
from .auth import enforce_rate_limit
from .dependencies import fetch_with_retry, get_http, get_redis

router = APIRouter()
_CACHE = {
    "cache-control": "public, max-age=300, s-maxage=3600, stale-while-revalidate=86400"
}


@router.get("/api/hall-of-fame")
async def hall_of_fame(request: Request, projection: str | None = None) -> JSONResponse:
    """Return per-issue historical credits or verified public queue assignments.

    Args:
        request:
            Public request with trusted proxy-normalised client identity.
        projection (optional):
            Select the live queue with 'queue', otherwise historical credits.

    Returns:
        Cached contributor or queue array, or a provider/rate-limit error.
    """
    try:
        address = request.client.host if request.client else "anonymous"
        await enforce_rate_limit(
            redis=await get_redis(request=request),
            key="euroeval:public:hall:" + hashlib.sha256(address.encode()).hexdigest(),
            limit=60,
            window_seconds=60,
        )
    except Exception:
        return JSONResponse(
            {"error": "Too many requests."},
            status_code=429,
            headers={**_CACHE, "retry-after": "60"},
        )
    http = get_http(request=request)
    headers = {
        "accept": "application/vnd.github+json",
        "x-github-api-version": "2022-11-28",
    }
    if token := os.getenv("GITHUB_TOKEN"):
        headers["authorization"] = f"Bearer {token}"
    queue: list[dict[str, object]] = []
    counts: dict[str, dict[str, object]] = {}
    try:
        for page in range(1, 11):
            state = "open" if projection == "queue" else "closed"
            response = await fetch_with_retry(
                http=http,
                url=f"https://api.github.com/repos/EuroEval/EuroEval/issues?state={state}&per_page=100&page={page}&labels=model%20evaluation%20request",
                headers=headers,
            )
            response.raise_for_status()
            issues = t.cast(list[dict[str, object]], response.json())
            for issue in issues:
                marker = _signed(issue=issue)
                body = t.cast(str | None, issue.get("body"))
                if projection == "queue":
                    evaluators = _queue_evaluators(marker=marker)
                    selected = markers.selected_languages(body=body)
                    completed = (
                        {
                            entry["language"]
                            for entry in marker.get("submissions", [])
                            if entry["status"] in {"submitted", "accepted"}
                        }
                        if marker
                        else set()
                    )
                    complete = bool(selected) and set(selected) <= completed
                    if evaluators or complete:
                        queue.append(
                            {
                                "number": issue["number"],
                                "evaluators": evaluators,
                                "allLanguagesComplete": complete,
                            }
                        )
                    continue
                if not _model_request(title=t.cast(str, issue["title"]), body=body):
                    continue
                assignees = t.cast(
                    list[dict[str, str]],
                    issue.get("assignees")
                    or ([issue["assignee"]] if issue.get("assignee") else []),
                )
                credited = {item["login"].lower(): item["login"] for item in assignees}
                if marker:
                    credited.update(
                        {
                            entry["verified_contributor"].strip().lower(): entry[
                                "verified_contributor"
                            ].strip()
                            for entry in marker.get("submissions", [])
                            if entry["status"] == "accepted"
                            and entry.get("ownership_mode") == "public"
                            and entry["verified_contributor"].strip()
                        }
                    )
                for key, login in credited.items():
                    if key == "saattrupdan":
                        continue
                    if key in counts:
                        counts[key]["count"] = t.cast(int, counts[key]["count"]) + 1
                    else:
                        avatar = next(
                            (
                                item.get("avatar_url")
                                for item in assignees
                                if item["login"].lower() == key
                                and item.get("avatar_url")
                            ),
                            None,
                        )
                        counts[key] = {
                            "login": login,
                            "count": 1,
                            "avatarUrl": avatar or _avatar(login=login),
                        }
            if len(issues) < 100:
                break
    except Exception:
        return JSONResponse(
            {"error": "GitHub retrieval failed."}, status_code=502, headers=_CACHE
        )
    result = (
        queue
        if projection == "queue"
        else sorted(
            counts.values(),
            key=lambda item: (-t.cast(int, item["count"]), str(item["login"]).lower()),
        )
    )
    return JSONResponse(result, headers=_CACHE)


def _avatar(login: str) -> str:
    """Construct the existing public GitHub avatar fallback.

    Args:
        login:
            Verified or historically credited GitHub login.

    Returns:
        Encoded public avatar URL.
    """
    return f"https://github.com/{quote(login, safe='')}.png?size=64"


def _model_request(title: str, body: str | None) -> bool:
    """Recognise historical requests, including non-Hub model identifiers.

    Args:
        title:
            Historical issue title.
        body:
            Historical request form.

    Returns:
        Whether a non-placeholder model identifier is present.
    """
    match = re.search(r"(?:^|\n)#{1,6}\s*Model ID\s*\n+([^\n]+)", body or "", re.I)
    if match:
        candidate = match[1].strip().strip("`*_").strip()
        if candidate and candidate != "<model-name>":
            return True
    prefix = markers.TITLE_PREFIX + " "
    candidate = title[len(prefix) :].strip() if title.startswith(prefix) else ""
    return bool(candidate and candidate != "<model-name>")


def _queue_evaluators(marker: markers.VolunteerMarker | None) -> list[dict[str, str]]:
    """Project only live public leases and pending public submissions.

    Args:
        marker:
            Verified marker or no trusted public ownership.

    Returns:
        Case-insensitively distinct evaluator logins and avatar URLs.
    """
    if marker is None:
        return []
    logins = [
        entry["contributor"]
        for entry in marker["leases"]
        if entry.get("ownership_mode") == "public"
        and markers.timestamp(value=entry["expires_at"]) > time.time() * 1000
    ]
    logins.extend(
        entry["verified_contributor"]
        for entry in marker.get("submissions", [])
        if entry.get("ownership_mode") == "public" and entry["status"] == "submitted"
    )
    unique: dict[str, str] = {}
    for login in logins:
        if login.strip() and login.strip().lower() not in unique:
            unique[login.strip().lower()] = login.strip()
    return [
        {"login": login, "avatar_url": _avatar(login=login)}
        for login in unique.values()
    ]


def _signed(issue: dict[str, object]) -> markers.VolunteerMarker | None:
    """Fail closed for public ownership while leaving historical credits available.

    Args:
        issue:
            GitHub issue projection.

    Returns:
        Verified issue-bound marker, or none when unavailable or untrusted.
    """
    marker = markers.parse_volunteer_marker(body=t.cast(str | None, issue.get("body")))
    try:
        return (
            marker
            if marker
            and markers.verify_volunteer_marker(
                issue_number=t.cast(int, issue["number"]), marker=marker
            )
            else None
        )
    except Exception:
        return None
