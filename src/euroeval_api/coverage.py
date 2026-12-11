"""Read trusted canonical and staged coverage for runtime result identities."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import typing as t
from urllib.parse import quote

import httpx
from fastapi import HTTPException
from packaging.version import Version
from redis.asyncio import Redis

from euroeval_worker.types import parse_identity_suffixes

from . import markers
from .dependencies import require_env
from .github import GitHub
from .leases import Lease
from .state import redis_get_json

OBJECT_LIMIT_BYTES = 1_048_576
COVERAGE_PARALLELISM = 6
BUCKET_REPO = "EuroEval/results"
_BUCKET_URL = f"https://huggingface.co/buckets/{BUCKET_REPO}/resolve/"


class Coverage(t.TypedDict):
    """Verified coverage for the supplied runtime identities."""

    covered_identity_suffixes: list[str]
    covered_records: list[dict[str, object]]


async def remember_covered_plan(*, redis: Redis, lease: Lease) -> None:
    """Retain a freshly verified canonical-only plan for at most 24 hours.

    Args:
        redis: Authoritative ephemeral queue state.
        lease: Owned lease whose full plan was independently checked as canonical.
    """
    await redis.set(
        name=_covered_plan_key(
            model_id=lease["model_id"],
            revision=lease["model_revision"],
            language=lease["language"],
            euroeval_version=lease["euroeval_version"],
            worker_version=lease["worker_version"],
            image_digest=lease["image_digest"],
            model_type=lease["model_type"],
        ),
        value=json.dumps({"identities": lease["applicable_identity_suffixes"]}),
        ex=24 * 3600,
    )


def _covered_plan_key(
    *,
    model_id: str,
    revision: str,
    language: str,
    euroeval_version: str,
    worker_version: str,
    image_digest: str,
    model_type: str,
) -> str:
    """Locate a bounded plan hint for exactly matching runtime provenance.

    Args:
        model_id: Exact model identity.
        revision: Resolved model revision.
        language: Candidate language code.
        euroeval_version: Benchmark release provenance.
        worker_version: Worker release provenance.
        image_digest: Worker image provenance.
        model_type: Resolved model capability family.

    Returns:
        Server-owned queue hint key.
    """
    context = [
        model_id,
        revision,
        language,
        euroeval_version,
        worker_version,
        image_digest,
        model_type,
    ]
    digest = hashlib.sha256(
        json.dumps(context, separators=(",", ":")).encode()
    ).hexdigest()
    return f"euroeval:worker:covered-plan:{digest}"


async def verified_covered_plan(
    *,
    redis: Redis,
    http: httpx.AsyncClient,
    model_id: str,
    revision: str,
    language: str,
    euroeval_version: str,
    worker_version: str,
    image_digest: str,
    model_type: str,
) -> bool:
    """Skip a remembered plan only after checking its canonical coverage afresh.

    Args:
        redis: Authoritative ephemeral queue state.
        http: Injected coverage provider client.
        model_id: Candidate model identity.
        revision: Resolved model revision.
        language: Candidate language code.
        euroeval_version: Installed benchmark release.
        worker_version: Installed worker release.
        image_digest: Worker image provenance.
        model_type: Resolved model capability family.

    Returns:
        Whether matching, unexpired runtime work is still completely canonical.
    """
    key = _covered_plan_key(
        model_id=model_id,
        revision=revision,
        language=language,
        euroeval_version=euroeval_version,
        worker_version=worker_version,
        image_digest=image_digest,
        model_type=model_type,
    )
    remembered = await redis_get_json(redis=redis, key=key)
    if not isinstance(remembered, dict):
        return False
    try:
        identities = list(parse_identity_suffixes(remembered.get("identities")))
    except ValueError:
        await redis.delete(key)
        return False
    coverage = await read_coverage(
        http=http, model_id=model_id, identity_suffixes=identities
    )
    if (
        set(identities) <= set(coverage["covered_identity_suffixes"])
        and not coverage["covered_records"]
    ):
        return True
    await redis.delete(key)
    return False


async def read_coverage(
    *, http: httpx.AsyncClient, model_id: str, identity_suffixes: list[str]
) -> Coverage:
    """Read verified coverage without selecting or narrowing the runtime plan.

    Args:
        http: Injected canonical and private evidence client.
        model_id: Exact model identifier.
        identity_suffixes: Canonical ordinary runtime identities.

    Returns:
        Covered identities and verified staged records with producer provenance.

    Raises:
        HTTPException: If coverage cannot be established reliably.
    """
    suffixes = list(parse_identity_suffixes(identity_suffixes))
    cache: dict[str, asyncio.Task[bool]] = {}
    covered: set[str] = set()
    staged_records: list[dict[str, object]] = []

    async def check(suffix: str) -> bool:
        identity = _identity(suffix)
        dataset, split, shot = identity
        model = model_id.replace("/", "_")
        dataset = dataset.replace("/", "_")
        split_label = "val" if split is True else "test" if split is False else "none"
        shot_label = (
            "fewshot" if shot is True else "zeroshot" if shot is False else "none"
        )
        key = f"{model}/{dataset}__{split_label}__{shot_label}.json"
        if key not in cache:
            cache[key] = asyncio.create_task(_lookup(http, key, model_id, identity))
        return await cache[key]

    try:
        for offset in range(0, len(suffixes), COVERAGE_PARALLELISM):
            batch = suffixes[offset : offset + COVERAGE_PARALLELISM]
            results = await asyncio.gather(
                *(check(suffix) for suffix in batch), return_exceptions=True
            )
            failure = next(
                (result for result in results if isinstance(result, BaseException)),
                None,
            )
            if failure is not None:
                raise failure
            covered.update(
                suffix for suffix, exists in zip(batch, results, strict=True) if exists
            )
        staged = await _staged_records(http=http, model_id=model_id, suffixes=suffixes)
        for suffix, record in staged:
            covered.add(suffix)
            staged_records.append(record)
    except Exception as error:
        raise HTTPException(
            status_code=503, detail="Canonical coverage unavailable"
        ) from error
    return {
        "covered_identity_suffixes": [item for item in suffixes if item in covered],
        "covered_records": staged_records,
    }


def _identity(suffix: str) -> tuple[str, bool | None, bool | None]:
    """Parse dataset, validation split, and few-shot identity.

    Returns:
        Parsed identity components.

    Raises:
        _CoverageError: If the suffix is malformed.
    """
    parts = json.loads(suffix)
    if (
        not isinstance(parts, list)
        or len(parts) != 3
        or not isinstance(parts[0], str)
        or not parts[0]
        or any(item is not None and not isinstance(item, bool) for item in parts[1:])
    ):
        raise _CoverageError("Malformed identity")
    return parts[0], parts[1], parts[2]


class _CoverageError(Exception):
    """A canonical coverage check cannot produce a trustworthy answer."""


async def _lookup(
    http: httpx.AsyncClient,
    key: str,
    model_id: str,
    identity: tuple[str, bool | None, bool | None],
) -> bool:
    """Check one canonical result object and its persisted identity.

    Cancellation propagates to the caller.

    Returns:
        Whether the canonical result covers this identity.

    Raises:
        _CoverageError: If the object is unavailable or malformed.
        ValueError: If the persisted version is invalid.
    """
    url = _BUCKET_URL + quote(key, safe="/")
    try:
        async with http.stream(
            "GET",
            url,
            headers={"Range": f"bytes=0-{OBJECT_LIMIT_BYTES - 1}"},
            follow_redirects=True,
        ) as response:
            if response.status_code == 404:
                return False
            if response.status_code < 200 or response.status_code >= 300:
                raise _CoverageError("Canonical coverage unavailable")
            length = response.headers.get("content-length")
            if length is not None and int(length) > OBJECT_LIMIT_BYTES:
                raise _CoverageError("Canonical result exceeds coverage limit")
            raw = await _read_bounded(response)
    except Exception as error:
        raise _CoverageError("Canonical coverage lookup failed") from error
    try:
        record = json.loads(
            raw, parse_constant=lambda _: (_ for _ in ()).throw(ValueError())
        )
        if (
            not isinstance(record, dict)
            or record.get("schema_version") not in {"0.2.1", "0.3.0"}
            or not isinstance(record.get("evaluation_results"), list)
        ):
            raise ValueError
        model, library = record.get("model_info"), record.get("eval_library")
        details = (
            library.get("additional_details") if isinstance(library, dict) else None
        )
        if (
            not isinstance(model, dict)
            or not isinstance(library, dict)
            or library.get("name") != "euroeval"
            or not isinstance(library.get("version"), str)
            or not library["version"]
            or not isinstance(details, dict)
            or not isinstance(details.get("dataset"), str)
            or "validation_split" not in details
            or "few_shot" not in details
        ):
            raise ValueError
        Version(version=library["version"])
        split, shot = (
            _bool_or_null(details["validation_split"]),
            _bool_or_null(details["few_shot"]),
        )
    except (ValueError, TypeError, _CoverageError) as error:
        raise _CoverageError("Canonical result is malformed") from error
    aliases = [
        model.get("id"),
        model.get("name"),
        *(model.get("aliases") if isinstance(model.get("aliases"), list) else []),
    ]
    dataset, path_split, path_shot = identity
    if model_id not in aliases:
        return False
    if details["dataset"].replace("/", "_") != dataset.replace("/", "_") or (
        split,
        shot,
    ) != (path_split, path_shot):
        return False
    return True


def _bool_or_null(value: object) -> bool | None:
    """Convert the accepted persisted boolean representations.

    Returns:
        The boolean value or ``None``.

    Raises:
        _CoverageError: If the value is not an accepted representation.
    """
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in {"true", "false", "null"}:
        return {"true": True, "false": False, "null": None}[value.lower()]
    raise _CoverageError("Malformed identity")


async def _read_bounded(response: httpx.Response) -> bytes:
    """Read response content without exceeding the decoded-byte limit.

    Returns:
        Response body bytes.

    Raises:
        _CoverageError: If the body exceeds the limit.
    """
    data = bytearray()
    async for chunk in response.aiter_bytes():
        data.extend(chunk)
        if len(data) > OBJECT_LIMIT_BYTES:
            raise _CoverageError("Canonical result exceeds coverage limit")
    return bytes(data)


async def _staged_records(
    *, http: httpx.AsyncClient, model_id: str, suffixes: list[str]
) -> list[tuple[str, dict[str, object]]]:
    """Verify model-scoped checkpoint pointers without full maintainer review.

    Args:
        http: Authenticated provider client.
        model_id: Requested model, using main without revision-based filtering.
        suffixes: Current applicable identity alternatives.

    Returns:
        Distinct ordinary identities with verified bytes and producer provenance.
    """
    if not os.getenv("HF_STAGING_BUCKET"):
        return []
    bucket, token = require_env(name="HF_STAGING_BUCKET"), require_env(name="HF_TOKEN")
    prefix = f"volunteer/checkpoints/{hashlib.sha256(model_id.encode()).hexdigest()}"

    files = await _staged_files(http=http, bucket=bucket, token=token, prefix=prefix)
    semaphore = asyncio.Semaphore(COVERAGE_PARALLELISM)
    rejections: dict[tuple[str, int], asyncio.Task[bool]] = {}

    async def read(path: str) -> bytes:
        """Read bounded private evidence using server-owned paths.

        Args:
            path: Validated object path.

        Returns:
            Exact UTF-8 object bytes.

        """
        async with http.stream(
            "GET",
            f"https://huggingface.co/buckets/{bucket}/resolve/{quote(path, safe='/')}",
            headers={"authorization": f"Bearer {token}"},
            follow_redirects=True,
        ) as response:
            response.raise_for_status()
            return await _read_bounded(response)

    async def rejected(source: str, number: int) -> bool:
        """Check both durable rejection decisions and current signed issue state.

        Args:
            source: Original producing submission.
            number: Source evaluation request.

        Returns:
            Whether the source is rejected or cannot be trusted for reuse.
        """
        issue = await GitHub(http=http).get_issue(number=number)
        marker = markers.parse_volunteer_marker(body=issue["body"])
        if (
            marker is None
            or not markers.verify_volunteer_marker(issue_number=number, marker=marker)
            or markers.extract_model_id(title=issue["title"], body=issue["body"])
            != model_id
        ):
            return True
        if any(
            item["submission_id"] == source and item["status"] == "rejected"
            for item in marker.get("submissions", [])
        ):
            return True
        decision_prefix = f"volunteer/decisions/{source}"
        decisions = await _staged_files(
            http=http, bucket=bucket, token=token, prefix=decision_prefix
        )
        for item in decisions:
            path = t.cast(str, item.get("path", ""))
            if not (
                path == decision_prefix + ".json"
                or path.startswith(decision_prefix + "/")
            ) or not path.endswith(".json"):
                continue
            raw = await read(path)
            if (
                path != decision_prefix + ".json"
                and path.rsplit("/", 1)[1] != hashlib.sha256(raw).hexdigest() + ".json"
            ):
                return True
            decision = json.loads(raw)
            if (
                not isinstance(decision, dict)
                or decision.get("submission_id") != source
                or decision.get("issue_number") != number
                or decision.get("artifact") != "volunteer-review-decision/v1"
            ):
                return True
            if decision.get("outcome") == "rejected":
                return True
        return False

    async def check(path: str) -> tuple[str, dict[str, object]] | None:
        """Validate one immutable checkpoint and its exact referenced result.

        Args:
            path: Listed checkpoint path.

        Returns:
            Verified reference, or none when this checkpoint is unusable.
        """
        async with semaphore:
            try:
                parts = path.split("/")
                if (
                    len(parts) != 5
                    or "/".join(parts[:3]) != prefix
                    or any(part in {"", ".", ".."} for part in parts)
                    or "\\" in path
                ):
                    return None
                source, digest = parts[3], parts[4].removesuffix(".json")
                if not re.fullmatch(r"[0-9a-f]{64}", digest):
                    return None
                checkpoint = json.loads(await read(path))
                if not isinstance(checkpoint, dict):
                    return None
                identity = checkpoint.get("identity")
                if not isinstance(identity, str):
                    return None
                full = json.loads(identity)
                if not isinstance(full, list) or len(full) != 4 or full[0] != model_id:
                    return None
                suffix = json.dumps(full[1:], separators=(",", ":"), ensure_ascii=False)
                record_path = f"volunteer/submissions/{source}/results/{digest}.json"
                number = checkpoint.get("issue_number")
                if (
                    checkpoint.get("path") != record_path
                    or checkpoint.get("digest") != digest
                    or checkpoint.get("model_id") != model_id
                    or suffix not in suffixes
                    or str(full[1]).startswith("contamination-canary")
                    or not isinstance(number, int)
                    or isinstance(number, bool)
                    or not isinstance(checkpoint.get("verified_contributor"), str)
                    or not checkpoint["verified_contributor"]
                ):
                    return None
                key = (source, number)
                if key not in rejections:
                    rejections[key] = asyncio.create_task(rejected(source, number))
                if await rejections[key]:
                    return None
                raw = await read(record_path)
                if hashlib.sha256(
                    raw
                ).hexdigest() != digest or not _valid_staged_result(
                    json.loads(raw), model_id, _identity(suffix)
                ):
                    return None
                return suffix, {**checkpoint, "source_submission": source}
            except (httpx.HTTPError, ValueError, TypeError, KeyError, HTTPException):
                return None

    paths = [t.cast(str, item.get("path", "")) for item in files]
    found = await asyncio.gather(*(check(path) for path in paths))
    return [value for value in found if value is not None]


async def _staged_files(
    *, http: httpx.AsyncClient, bucket: str, token: str, prefix: str
) -> list[dict[str, object]]:
    """List bounded checkpoint metadata through the injected provider client.

    Args:
        http: Injected provider client.
        bucket: Private staging bucket.
        token: Server-owned bucket token.
        prefix: Server-owned bucket prefix.

    Returns:
        Validated file entries across provider pagination.

    Raises:
        HTTPException: If metadata is malformed, unsafe or unavailable.
    """
    base = f"https://huggingface.co/api/buckets/{bucket}/tree/"
    url: str | None = base + quote(prefix, safe="") + "?recursive=true"
    files = []
    for _ in range(100):
        if url is None:
            return files
        if not url.startswith(base):
            raise HTTPException(503, "Unsafe checkpoint pagination.")
        response = await http.get(url, headers={"authorization": f"Bearer {token}"})
        if response.status_code == 404:
            return files
        response.raise_for_status()
        value = response.json()
        if not isinstance(value, list) or not all(
            isinstance(item, dict) for item in value
        ):
            raise HTTPException(503, "Malformed checkpoint metadata.")
        files.extend(item for item in value if item.get("type") == "file")
        url = response.links.get("next", {}).get("url")
    raise HTTPException(503, "Checkpoint inventory exceeds safe limits.")


def _valid_staged_result(
    record: object, model_id: str, identity: tuple[str, bool | None, bool | None]
) -> bool:
    """Check staged result identity and supported persisted schema.

    Args:
        record: Decoded result object.
        model_id: Requested model.
        identity: Expected dataset, split and shot identity.

    Returns:
        Whether the persisted structure and identity are reusable.
    """
    if not isinstance(record, dict) or record.get("schema_version") not in {
        "0.2.1",
        "0.3.0",
    }:
        return False
    model, library = record.get("model_info"), record.get("eval_library")
    details = library.get("additional_details") if isinstance(library, dict) else None
    if (
        not isinstance(model, dict)
        or not isinstance(library, dict)
        or library.get("name") != "euroeval"
    ):
        return False
    if (
        not isinstance(details, dict)
        or not isinstance(library.get("version"), str)
        or not library["version"]
        or not isinstance(record.get("evaluation_results"), list)
        or not record["evaluation_results"]
    ):
        return False
    aliases = [
        model.get("id"),
        model.get("name"),
        *(model.get("aliases") if isinstance(model.get("aliases"), list) else []),
    ]
    try:
        return (
            model_id in aliases
            and details.get("dataset", "").replace("/", "_")
            == identity[0].replace("/", "_")
            and (
                _bool_or_null(details.get("validation_split")),
                _bool_or_null(details.get("few_shot")),
            )
            == identity[1:]
        )
    except (AttributeError, _CoverageError):
        return False
