"""Upload volunteer staging records to a verified private Hugging Face bucket."""

import asyncio
import collections.abc as c
import hashlib
import json
import logging
import re
import time

import httpx
from fastapi import HTTPException
from huggingface_hub import HfApi

from .dependencies import fetch_with_retry, require_env

_BUCKET_PATTERN = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
_CACHE_SECONDS = 60
_bucket_cache: dict[str, tuple[bool, float]] = {}
logger = logging.getLogger(__name__)


async def upload_checkpoint(
    http: httpx.AsyncClient,
    lease: c.Mapping[str, object],
    entry: c.Mapping[str, object],
) -> None:
    """Persist immutable provenance for an already uploaded submission record.

    The record itself remains in ``volunteer/submissions``; this server-owned
    checkpoint is an indexable pointer and carries its verified provenance.

    Raises:
        HTTPException: If required provenance is missing or invalid.
    """
    record_path = entry.get("path")
    digest = entry.get("digest")
    identity = entry.get("identity")
    model_id = lease.get("model_id")
    if not all(
        isinstance(value, str) and value for value in (record_path, digest, model_id)
    ) or not isinstance(identity, str):
        raise HTTPException(400, "Invalid checkpoint provenance.")
    provenance = {
        "path": record_path,
        "source_submission": lease.get("lease_id"),
        "digest": digest,
        "identity": identity,
        "failed": entry.get("failed", 0),
        "model_id": model_id,
        "language": lease.get("language"),
        "issue_number": lease.get("issue_number"),
        "verified_contributor": lease.get("contributor"),
        "euroeval_version": lease.get("euroeval_version"),
        "worker_version": lease.get("worker_version"),
        "image": lease.get("image_digest"),
        "lease": dict(lease),
    }
    checkpoint = hashlib.sha256(model_id.encode()).hexdigest()
    lease_id = lease.get("lease_id")
    if not isinstance(lease_id, str) or not lease_id:
        raise HTTPException(400, "Invalid checkpoint lease.")
    path = f"volunteer/checkpoints/{checkpoint}/{lease_id}/{digest}.json"
    await upload_staging(
        http=http, path=path, content=json.dumps(provenance, sort_keys=True)
    )


async def upload_staging(http: httpx.AsyncClient, path: str, content: str) -> None:
    """Upload exact UTF-8 content to the configured private staging bucket.

    Args:
        http:
            Shared HTTP client used to verify bucket privacy.
        path:
            Server-owned submission record or finalisation manifest path.
        content:
            Text content uploaded without transformation.

    Raises:
        HTTPException:
            If configuration, bucket privacy, lookup, path, or upload is invalid.
        asyncio.CancelledError:
            After an in-progress upload thread completes.
    """
    bucket = require_env(name="HF_STAGING_BUCKET")
    token = require_env(name="HF_TOKEN")
    if not _BUCKET_PATTERN.fullmatch(bucket):
        raise HTTPException(503, "HF_STAGING_BUCKET must be a namespace/bucket id.")
    if bucket.casefold() == "euroeval/results":
        raise HTTPException(503, "Canonical EuroEval results bucket is forbidden.")
    parts = path.split("/")
    if (
        len(parts) < 3
        or parts[:2]
        not in (
            ["volunteer", "submissions"],
            ["volunteer", "manifests"],
            ["volunteer", "checkpoints"],
        )
        or (parts[1] == "manifests" and (len(parts) != 3 or not path.endswith(".json")))
        or any(part in {"", ".", ".."} for part in parts)
        or "\\" in path
    ):
        raise HTTPException(400, "Invalid volunteer submission or manifest path.")

    cached = _bucket_cache.get(bucket)
    if cached is None or time.monotonic() - cached[1] > _CACHE_SECONDS:
        try:
            response = await fetch_with_retry(
                http=http,
                url=f"https://huggingface.co/api/buckets/{bucket}",
                headers={
                    "accept": "application/json",
                    "authorization": f"Bearer {token}",
                },
            )
            if not response.is_success:
                raise HTTPException(
                    502,
                    "Hugging Face bucket lookup failed with HTTP "
                    f"{response.status_code}.",
                )
            metadata: object = response.json()
            private = isinstance(metadata, dict) and metadata.get("private") is True
            _bucket_cache[bucket] = (private, time.monotonic())
            cached = _bucket_cache[bucket]
        except HTTPException:
            raise
        except Exception as error:
            raise HTTPException(502, "Hugging Face bucket lookup failed.") from error
    if not cached[0]:
        raise HTTPException(503, "HF_STAGING_BUCKET is not private; refusing upload.")

    task = asyncio.create_task(
        asyncio.to_thread(
            HfApi(endpoint="https://huggingface.co", token=token).batch_bucket_files,
            bucket_id=bucket,
            add=[(content.encode("utf-8"), path)],
        )
    )
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        await task
        raise
    except Exception as error:
        errno = (
            error.errno
            if isinstance(error, OSError) and isinstance(error.errno, int)
            else None
        )
        logger.error(
            "Hugging Face bucket upload failed (exception_type=%s, errno=%s)",
            type(error).__name__,
            errno,
        )
        raise HTTPException(502, "Hugging Face bucket upload failed.") from error
