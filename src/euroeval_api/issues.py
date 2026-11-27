"""Public issue-list endpoint backed by the GitHub queue."""

from __future__ import annotations

import asyncio
import os
import re
import typing as t

import httpx
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from .dependencies import get_http, get_redis
from .github import GitHub
from .markers import parse_volunteer_marker, verify_volunteer_marker
from .ownership import recover_queue_ownership

router = APIRouter()
REPOSITORY = "EuroEval/EuroEval"
QUEUE_LABEL = "model evaluation request"


@router.get("/api/issues")
async def list_issues(
    request: Request,
    state: t.Literal["open", "closed"] = Query(default="open"),
    page: str = Query(default="1"),
) -> JSONResponse:
    """List model-evaluation queue issues from GitHub.

    Args:
        request:
            Incoming request and application dependencies.
        state (optional):
            Queue state to retrieve. Defaults to open.
        page (optional):
            ASCII decimal page number from 1 through 50. Defaults to 1.

    Returns:
        GitHub issue JSON with provider response status and cache headers.

    Raises:
        HTTPException:
            If the GitHub request fails.
        CancelledError:
            If the request task is cancelled.
    """
    if re.fullmatch(r"[0-9]+", page) is None or not 1 <= int(page) <= 50:
        return JSONResponse(
            status_code=400,
            content={"error": "page must be an integer between 1 and 50."},
        )
    token = os.environ.get("GITHUB_TOKEN")
    headers = {
        "accept": "application/vnd.github+json",
        "x-github-api-version": "2022-11-28",
    }
    if token:
        headers["authorization"] = f"Bearer {token}"
    url = (
        f"https://api.github.com/repos/{REPOSITORY}/issues?state={state}"
        f"&per_page=100&page={page}&labels=model%20evaluation%20request"
    )
    try:
        response = await get_http(request).get(url, headers=headers)
    except asyncio.CancelledError:
        raise
    except httpx.HTTPError as error:
        raise HTTPException(status_code=502, detail="GitHub request failed") from error
    if response.status_code >= 400:
        return JSONResponse(
            status_code=response.status_code,
            content=response.text,
            headers={
                "cache-control": "public, s-maxage=60, stale-while-revalidate=300"
            },
        )
    issues = response.json()
    if state == "open" and token and isinstance(issues, list):
        await _recover_ownership(request=request, issues=issues)
        await _backfill_labels(request=request, issues=issues, token=token)
    return JSONResponse(
        status_code=200,
        content=issues,
        headers={"cache-control": "public, s-maxage=60, stale-while-revalidate=300"},
    )


async def _backfill_labels(
    request: Request, issues: list[dict[str, object]], token: str
) -> None:
    """Best-effort label unclassified model issues using Hugging Face metadata.

    Args:
        request:
            Request providing the reusable HTTP client.
        issues:
            Returned GitHub issues, updated only after successful writes.
        token:
            GitHub token authorised to add issue labels.
    """
    http = get_http(request)
    semaphore = asyncio.Semaphore(8)

    async def backfill(issue: dict[str, object]) -> None:
        labels = issue.get("labels", [])
        names = (
            {
                label if isinstance(label, str) else label.get("name", "")
                for label in labels
                if isinstance(label, (str, dict))
            }
            if isinstance(labels, list)
            else set()
        )
        if names & {"gguf", "not-gguf"}:
            return
        title = issue.get("title", "")
        body = issue.get("body") or ""
        match = re.search(
            r"(?:https?://huggingface\.co/)?([\w.-]+/[\w.-]+)", f"{title} {body}"
        )
        if match is None:
            return
        model = match.group(1).split(":", 1)[0]
        label = "not-gguf"
        async with semaphore:
            try:
                hub = await http.get(f"https://huggingface.co/api/models/{model}")
                if hub.is_success:
                    metadata = hub.json()
                    files = (
                        metadata.get("siblings", [])
                        if isinstance(metadata, dict)
                        else []
                    )
                    filenames = [
                        str(item.get("rfilename", "")).lower()
                        for item in files
                        if isinstance(item, dict)
                    ]
                    tags = (
                        metadata.get("tags", []) if isinstance(metadata, dict) else []
                    )
                    library = (
                        metadata.get("library_name", "")
                        if isinstance(metadata, dict)
                        else ""
                    )
                    gguf = (
                        "gguf" in [str(tag).lower() for tag in tags]
                        or str(library).lower() == "gguf"
                        or any(name.endswith(".gguf") for name in filenames)
                    )
                    if gguf and not any(
                        name.endswith(".safetensors") for name in filenames
                    ):
                        label = "gguf"
                number = issue.get("number")
                if not isinstance(number, int):
                    return
                added = await http.post(
                    f"https://api.github.com/repos/{REPOSITORY}/issues/{number}/labels",
                    headers={
                        "authorization": f"Bearer {token}",
                        "accept": "application/vnd.github+json",
                    },
                    json={"labels": [label]},
                )
                if added.is_success:
                    issue["labels"] = (
                        [*labels, {"name": label}]
                        if isinstance(labels, list)
                        else [{"name": label}]
                    )
            except asyncio.CancelledError:
                raise
            except Exception:
                return

    await asyncio.gather(*(backfill(issue) for issue in issues))


async def _recover_ownership(request: Request, issues: list[dict[str, object]]) -> None:
    """Recover expired signed leases without making queue reads depend on Redis.

    Args:
        request:
            Request supplying the configured Redis connection pool.
        issues:
            GitHub issue objects to update in place.

    Raises:
        CancelledError:
            If the request task is cancelled.
    """
    try:
        redis = await get_redis(request)
        github = GitHub(get_http(request))
        for issue in issues:
            number = issue.get("number")
            if not isinstance(number, int):
                continue
            body = issue.get("body")
            marker = parse_volunteer_marker(body if isinstance(body, str) else None)
            if marker is None or not verify_volunteer_marker(number, marker):
                continue
            recovered = await recover_queue_ownership(
                redis=redis, github=github, issue_number=number
            )
            if recovered is not None:
                issue["body"] = recovered.issue["body"]
                issue["assignees"] = recovered.issue.get("assignees", [])
                assignees = issue["assignees"]
                issue["assignee"] = assignees[0] if assignees else None
    except asyncio.CancelledError:
        raise
    except Exception:
        return
