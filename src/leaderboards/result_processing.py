"""Process EuroEval records into per-model result files.

This module is the orchestrator: it loads raw records, deduplicates them,
repairs and validates their metadata, and writes the processed results as one
JSON file per logical result, both locally in RESULTS_DIR and to the Hugging
Face results bucket.
"""

from __future__ import annotations

import json
import logging
import re
import typing as t
from collections import Counter
from collections.abc import Callable, Set
from pathlib import Path

from huggingface_hub import HfApi
from tqdm.auto import tqdm

from .cache import Cache
from .canonical_publication import BucketApi, CanonicalPublisher
from .constants import HF_RESULTS_BUCKET, RESULTS_DIR
from .contamination_canary import (
    filter_leaderboard_records,
    load_canary_exclusions,
    process_contamination_canaries,
)
from .evaluation_common import resolve_hf_token
from .model_metadata import add_missing_entries, fix_metadata, record_is_valid
from .progress import action_progress
from .record_fields import deduplicate_records
from .records import get_model_name
from .result_conflicts import ConflictDecision
from .result_identity import ResultIdentity, identity_from_eee_record, identity_to_path
from .result_loading import load_raw_results
from .result_reconciliation import encode_processed_result, reconcile_processed_results

logger = logging.getLogger(__name__)


def load_leaderboard_results(
    *, backup_offsite: bool = True, persisted_exclusions: Set[str] | None = None
) -> list[dict[str, t.Any]]:
    """Load results once and score stored canary evidence for leaderboard visibility.

    This is used when callers intentionally skip ordinary result processing but still
    need auxiliary records and positively detected models excluded from generated
    leaderboards. Raw result reads remain unaffected.

    Args:
        backup_offsite:
            Whether the initial recovery snapshot is also archived offsite. Standalone
            callers retain the historical offsite behaviour.
        persisted_exclusions:
            Validated durable exclusions captured for this run. When omitted, load
            them before reading results.

    Returns:
        Loaded records with auxiliary records and excluded models removed.
    """
    if persisted_exclusions is None:
        persisted_exclusions = load_canary_exclusions()
    records = load_raw_results(backup_offsite=backup_offsite, refresh_bucket=True)
    _, _, excluded_models, canary_report = process_contamination_canaries(
        records=records, persisted_exclusions=persisted_exclusions
    )
    if canary_report.get("status") == "unavailable":
        logger.warning(
            "Contamination-canary scoring unavailable at stage %s (%s).",
            canary_report.get("stage", "unknown"),
            canary_report.get("reason", "unknown_error"),
        )
    return filter_leaderboard_records(records=records, excluded_models=excluded_models)


def process_results(
    min_version: str,
    min_number_of_model_records: int,
    banned_versions: list[str],
    banned_model_patterns: list[re.Pattern],
    api_model_patterns: list[re.Pattern],
    trained_from_scratch_patterns: list[re.Pattern],
    upload_to_bucket: bool = False,
    conflict_resolver: Callable[..., ConflictDecision] | None = None,
    backup_offsite: bool = True,
    *,
    persisted_exclusions: Set[str] | None = None,
) -> list[dict[str, t.Any]]:
    """Process EuroEval records from a JSONL file.

    Args:
        min_version:
            The minimum EuroEval version to include.
        min_number_of_model_records:
            The minimum number of records for a model to be included.
        banned_versions:
            A list of banned EuroEval versions to filter out.
        banned_model_patterns:
            A list of regex patterns to filter out models that should not be
            included.
        api_model_patterns:
            A list of regex patterns for API inference models.
        trained_from_scratch_patterns:
            A list of regex patterns for trained-from-scratch models.
        upload_to_bucket (optional):
            Whether to sync the processed per-model files to the Hugging Face
            results bucket. Defaults to False.
        conflict_resolver (optional):
            Terminal adapter for unresolved duplicate result identities. Defaults to
            automatic-only policy for library callers.
        backup_offsite:
            Whether the initial recovery snapshot is also archived offsite. The
            standalone default preserves historical behaviour.
        persisted_exclusions:
            Validated durable exclusions captured for this run. When omitted, load
            them before reading results.

    Returns:
        Reconciled public records eligible for leaderboard generation. These are the
        exact winners written and optionally published; canary-excluded models are
        omitted, although their ordinary records remain in storage.
    """
    if persisted_exclusions is None:
        persisted_exclusions = load_canary_exclusions()
    # Keep storage-identity contenders intact until the model-wide resolver sees them.
    records = load_raw_results(
        backup_offsite=backup_offsite, deduplicate=False, refresh_bucket=True
    )
    records, canary_records, excluded_models, canary_report = (
        process_contamination_canaries(
            records=records, persisted_exclusions=persisted_exclusions
        )
    )
    if canary_report.get("status") == "unavailable":
        logger.warning(
            "Contamination-canary scoring unavailable at stage %s (%s).",
            canary_report.get("stage", "unknown"),
            canary_report.get("reason", "unknown_error"),
        )

    # Build the metadata cache from the synced per-model result files.
    with action_progress(description="Building result metadata cache"):
        cache = Cache.from_results_dir(RESULTS_DIR)
    num_raw_records = len(records)

    records = deduplicate_records(records=records)
    num_duplicates = num_raw_records - len(records)
    if num_duplicates:
        logger.info(f"Removed {num_duplicates:,} duplicates.")

    fixed_records = [
        fix_metadata(record=record)
        for record in tqdm(records, desc="Fixing metadata in records")
    ]

    processed_records = [
        record
        for record in tqdm(fixed_records, desc="Validating result records")
        if record_is_valid(
            record=record,
            min_version=min_version,
            banned_versions=banned_versions,
            banned_model_patterns=banned_model_patterns,
            api_model_patterns=api_model_patterns,
        )
    ]

    # Remove records for models with few records
    with action_progress(description="Counting model result scopes"):
        counter = Counter([get_model_name(record) for record in processed_records])
    processed_records = [
        record
        for record in tqdm(processed_records, desc="Applying model result counts")
        if counter[get_model_name(record)] >= min_number_of_model_records
    ]

    num_invalid_records = num_raw_records - num_duplicates - len(processed_records)
    if num_invalid_records > 0:
        logger.info(f"Removed {num_invalid_records:,} invalid records.")

    processed_records = [
        add_missing_entries(
            record=record,
            trained_from_scratch_patterns=trained_from_scratch_patterns,
            cache=cache,
        )
        for record in tqdm(processed_records, desc="Adding missing entries")
    ]
    upload_options: dict[str, t.Any] = {}
    if cache.removed_models:
        upload_options["removed_models"] = cache.removed_models
    if conflict_resolver is not None:
        upload_options["conflict_resolver"] = conflict_resolver
    reconciled_records = _upload_per_model_files(
        processed_records=processed_records,
        upload_to_bucket=upload_to_bucket,
        **upload_options,
    )
    # Completion-bearing evidence remains local/private and is never uploaded to
    # the public canonical results bucket.
    _upload_per_model_files(
        processed_records=canary_records,
        upload_to_bucket=False,
        local_only_label="private contamination-canary",
    )
    load_raw_results.cache_clear()
    logger.info("Cleared load_raw_results cache.")
    return filter_leaderboard_records(
        records=reconciled_records, excluded_models=excluded_models
    )


def _upload_per_model_files(
    processed_records: list[dict[str, t.Any]],
    upload_to_bucket: bool = False,
    local_only_label: str | None = None,
    removed_models: set[str] | None = None,
    conflict_resolver: Callable[..., ConflictDecision] | None = None,
) -> list[dict[str, t.Any]]:
    """Write one JSON file per logical result and optionally sync to the HF bucket.

    Each record is written to
    ``results/<sanitise(model_id)>/<dataset>__<split>__<shot>.json``.
    If two records resolve to the same path, the canonical result-conflict policy
    selects a compatible metadata superset or newer evaluation, and unresolved
    conflicts fail closed. Records with unresolvable model identities are dropped
    with a log line.

    Args:
        processed_records:
            The processed records to upload.
        upload_to_bucket (optional):
            Whether to sync the written files to the Hugging Face results
            bucket. If False, files are only written locally to RESULTS_DIR,
            and no HF_TOKEN is required. Defaults to False.
        local_only_label (optional):
            Safe description for local-only files, such as private canary
            results, included in the non-upload log message.
        removed_models (optional):
            Exact model identifiers excluded by the operator during enrichment.
        conflict_resolver (optional):
            Terminal adapter for unresolved records; omitted callers fail closed.

    Returns:
        The final records selected for each written path, in path insertion order.

    Raises:
        RuntimeError:
            If HF_TOKEN is not set or bucket sync fails, when uploading.
    """
    hf_token = resolve_hf_token() if upload_to_bucket else None
    if upload_to_bucket and not hf_token:
        raise RuntimeError(
            "HF_TOKEN not set. Cannot upload results to Hugging Face bucket. "
            "Run 'hf auth login' or set the HF_TOKEN environment variable."
        )

    records: list[dict[str, t.Any]] = []
    paths: dict[ResultIdentity, Path] = {}
    for record in processed_records:
        try:
            identity = identity_from_eee_record(record)
            if removed_models and identity[0] in removed_models:
                continue
            path = identity_to_path(identity)
        except (ValueError, TypeError, AttributeError) as error:
            logger.warning("Dropping record with unresolvable identity: %s", error)
            continue
        records.append(record)
        paths[identity] = RESULTS_DIR / path
    dropped_count = len(processed_records) - len(records)
    sources: dict[ResultIdentity, bytes] = {}
    if upload_to_bucket:
        for identity, path in tqdm(
            paths.items(), desc="Capturing local result predecessors"
        ):
            if path.is_file():
                sources[identity] = path.read_bytes()
    batch = reconcile_processed_results(
        records=records, sources=sources, conflict_resolver=conflict_resolver
    )
    payloads = list(batch.payloads.values())
    hf_results_bucket = f"hf://buckets/{HF_RESULTS_BUCKET}"
    publisher = None
    if upload_to_bucket:
        publisher = CanonicalPublisher(
            api=t.cast(BucketApi, HfApi()),
            token=hf_token or "",
            bucket=HF_RESULTS_BUCKET,
        )
        with action_progress(description="Preparing canonical result publication"):
            publisher.prepare(
                records=payloads, sources=batch.sources, decisions=batch.decisions
            )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    written_count = 0
    logger.info("Writing result files...")
    for identity, payload in tqdm(
        batch.payloads.items(), desc="Writing local result files"
    ):
        written_count += _write_record_file(path=paths[identity], payload=payload)

    if upload_to_bucket:
        assert publisher is not None
        with publisher.session() as session:
            with action_progress(description="Publishing canonical results"):
                session.publish(
                    records=payloads, sources=batch.sources, decisions=batch.decisions
                )
        logger.info(f"Published {len(payloads):,} result files to {hf_results_bucket}.")
    else:
        if local_only_label is not None:
            logger.info(
                f"Wrote {written_count:,} {local_only_label} result file(s) "
                "locally; not uploaded to the public results bucket."
            )
        else:
            logger.info(
                f"Skipped uploading {written_count:,} result file(s) to "
                f"{hf_results_bucket} (upload_to_bucket=False)."
            )

    if dropped_count > 0:
        logger.info(f"Dropped {dropped_count:,} records with unresolvable identities.")

    return list(batch.records.values())


def _write_record_file(*, path: Path, payload: bytes) -> bool:
    """Write the selected payload, preserving the local trailing newline convention.

    Args:
        path: Local canonical record path.
        payload: Exact compact publication payload.

    Returns:
        Whether the local file was written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        existing = json.loads(path.read_text(encoding="utf-8"))
        if encode_processed_result(existing) == payload:
            return False
    except (ValueError, OSError):
        pass
    path.write_bytes(payload + b"\n")
    return True
