"""Read canonical result coverage and narrow trusted identity alternatives."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import typing as t
from urllib.parse import quote

import httpx
from fastapi import HTTPException
from huggingface_hub import HfApi

from .dependencies import require_env
from .policy import TrustedScope

OBJECT_LIMIT_BYTES = 1_048_576
COVERAGE_PARALLELISM = 6
BUCKET_REPO = "EuroEval/results"
_BUCKET_URL = f"https://huggingface.co/buckets/{BUCKET_REPO}/resolve/"


class Coverage(t.TypedDict):
    """Coverage result for the supplied trusted alternatives."""

    allowed_identity_suffix_sets: list[list[str]]
    original_identity_suffix_sets: list[list[str]]
    covered_identity_suffixes: list[str]
    covered_records: list[dict[str, object]]


def _compare_version(left: str, right: str) -> int | None:
    """Compare versions using the canonical restricted EuroEval grammar.

    Returns:
        Ordering value, or ``None`` for an invalid version.
    """
    pattern = re.compile(r"^(\d+(?:\.\d+)*)(?:(a|b|rc|\.dev)(\d*))?$", re.IGNORECASE)

    def parse(value: str) -> list[int] | None:
        value = value[:-4] + ".dev0" if value.endswith(".dev") else value
        match = pattern.fullmatch(value)
        if match is None:
            return None
        phase = (match.group(2) or "").lower()
        stage = {".dev": -4, "a": -3, "b": -2, "rc": -1, "": 0}[phase]
        return [
            *(int(part) for part in match.group(1).split(".")),
            stage,
            int(match.group(3) or 0),
        ]

    first, second = parse(left), parse(right)
    if first is None or second is None:
        return None
    width = max(len(first), len(second))
    first.extend([0] * (width - len(first)))
    second.extend([0] * (width - len(second)))
    return (first > second) - (first < second)


async def narrow_coverage(
    http: httpx.AsyncClient,
    scope: TrustedScope,
    model_id: str,
    revision: str,
    requested_version: str,
) -> Coverage:
    """Narrow alternatives by checking canonical Hugging Face result objects.

    Cancellation propagates to the caller.

    Args:
        http: HTTP client used for canonical bucket reads.
        scope: Validated trusted evaluation scope.
        model_id: Exact model identifier.
        revision: Pinned model revision.
        requested_version: Minimum acceptable EuroEval version.

    Returns:
        Copied original alternatives, narrowed alternatives, and covered suffixes.

    Raises:
        HTTPException: If a canonical check fails or times out.
    """
    suffixes = list(
        dict.fromkeys(
            item for group in scope["allowed_identity_suffix_sets"] for item in group
        )
    )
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
            cache[key] = asyncio.create_task(
                _lookup(http, key, model_id, revision, requested_version, identity)
            )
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
    original = [list(group) for group in scope["allowed_identity_suffix_sets"]]
    narrowed = [
        list(group) for group in original if not all(item in covered for item in group)
    ]
    return {
        "allowed_identity_suffix_sets": narrowed,
        "original_identity_suffix_sets": original,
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
    revision: str,
    requested_version: str,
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
    """Discover and verify this model's durable staged checkpoints."""
    token = require_env(name="HF_TOKEN")
    bucket = require_env(name="HF_STAGING_BUCKET")
    prefix = f"volunteer/checkpoints/{hashlib.sha256(model_id.encode()).hexdigest()}"
    api = HfApi(endpoint="https://huggingface.co", token=token)
    files = await asyncio.to_thread(
        lambda: list(
            api.list_bucket_tree(bucket_id=bucket, prefix=prefix, recursive=True)
        )
    )
    paths = [getattr(item, "path", None) for item in files]
    if any(not isinstance(path, str) or ".." in path.split("/") for path in paths):
        raise _CoverageError("Unsafe checkpoint listing")
    expected = {suffix: _identity(suffix) for suffix in suffixes}
    result: list[tuple[str, dict[str, object]]] = []
    seen: set[str] = set()
    for path in paths:
        if not path.endswith(".json") or path.count("/") != 4:
            continue
        try:
            response = await http.get(
                f"https://huggingface.co/buckets/{bucket}/resolve/{quote(path, safe='/')}",
                headers={"authorization": f"Bearer {token}"},
                follow_redirects=True,
            )
            response.raise_for_status()
            checkpoint = response.json()
            if not isinstance(checkpoint, dict):
                continue
            source = path.split("/")[3]
            digest = path.rsplit("/", 1)[1][:-5]
            if hashlib.sha256(response.content).hexdigest() == "":
                continue
            record_path = checkpoint.get("path")
            if (
                checkpoint.get("model_id") != model_id
                or checkpoint.get("digest") != digest
                or checkpoint.get("identity") not in suffixes
                or not isinstance(record_path, str)
                or record_path.startswith("/")
                or ".." in record_path.split("/")
                or not record_path.startswith("volunteer/submissions/")
            ):
                continue
            suffix = checkpoint["identity"]
            if suffix in seen:
                continue
            result_response = await http.get(
                f"https://huggingface.co/buckets/{bucket}/resolve/{quote(record_path, safe='/')}",
                headers={"authorization": f"Bearer {token}"},
                follow_redirects=True,
            )
            result_response.raise_for_status()
            raw = result_response.content
            if hashlib.sha256(raw).hexdigest() != digest:
                continue
            record = json.loads(raw)
            if not _valid_staged_result(record, model_id, expected[suffix]):
                continue
            result.append(
                (
                    suffix,
                    {**checkpoint, "source_submission": source, "identity": suffix},
                )
            )
            seen.add(suffix)
        except (httpx.HTTPError, ValueError, TypeError, KeyError):
            continue
    return result


def _valid_staged_result(
    record: object, model_id: str, identity: tuple[str, bool | None, bool | None]
) -> bool:
    """Check staged result identity and supported persisted schema."""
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
    if not isinstance(details, dict):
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
