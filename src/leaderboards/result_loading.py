"""Loading of results, to be converted into leaderboards."""

from __future__ import annotations

import logging
import typing as t

from tqdm.auto import tqdm

from .backup import backup_results
from .bucket_sync import download_missing_bucket_files
from .constants import NEW_RESULTS_PATH, RESULTS_DIR
from .contamination_canary import is_canary_record
from .eee_validation import is_eee_record
from .jsonl_io import load_records_from_jsonl_files, load_records_from_result_tree
from .progress import action_progress
from .result_identity import dedup_newer_record, identity_from_eee_record

logger = logging.getLogger(__name__)

_EXCLUDED_MODELS: frozenset[str] = frozenset()
_HIDE_AUXILIARY_RESULTS = False
_RESULT_CACHE: dict[
    tuple[bool, bool], tuple[tuple[object, ...], list[dict[str, t.Any]]]
] = {}


def _clear_result_cache() -> None:
    """Clear successful loader results for compatibility with existing callers."""
    _RESULT_CACHE.clear()


def configure_leaderboard_result_filter(*, excluded_models: set[str]) -> None:
    """Configure filtering for later leaderboard reads in this process.

    Args:
        excluded_models:
            Base model IDs that the maintainer chose to remove.
    """
    global _EXCLUDED_MODELS, _HIDE_AUXILIARY_RESULTS  # noqa: PLW0603
    _EXCLUDED_MODELS = frozenset(excluded_models)
    _HIDE_AUXILIARY_RESULTS = True
    load_raw_results.cache_clear()


def load_raw_results(
    *, backup_offsite: bool = True, deduplicate: bool = True
) -> list[dict[str, t.Any]]:
    """Load all EEE-format results from the results directory.

    Syncs the EuroEval/results bucket into RESULTS_DIR, then reads every
    per-record JSON file from the tree structure
    (``results/<model>/<dataset>__<split>__<shot>.json``). Records staged in
    NEW_RESULTS_PATH (a transient JSONL file) are folded in (and the staging
    file removed) so manually added results are picked up exactly once. No
    distinction is made between raw and processed results; leaderboard consumers
    receive the EEE records exactly as stored.

    By default, ordinary records are deduplicated by canonical storage identity using
    :func:`.result_identity.dedup_newer_record`. Callers that resolve conflicts with
    a broader batch inventory can disable that step. Auxiliary canary records remain
    distinct until private scoring has rejected immutable conflicts or selected the
    newest mutable snapshot.

    Only the EEE envelope structure is validated here. The "precious" metadata
    fields (commercially_licensed, open, trained_from_scratch) are intentionally
    not required at load time: results posted from compute VMs can't supply them,
    so they're filled in later by the interactive ``add_missing_entries`` step
    and enforced when the processed records are written back out.

    Args:
        backup_offsite:
            Whether the recovery snapshot taken after synchronisation is also
            archived offsite. Standalone reads preserve offsite backup behaviour.
        deduplicate:
            Whether ordinary storage-identity contenders are automatically reduced
            to one record. Disable this when the caller resolves conflicts batch-wide.

    Returns:
        All evaluation results in EEE format. Ordinary records are deduplicated by
        storage identity unless ``deduplicate`` is false; auxiliary records retain
        candidate snapshots for scoring.

    Raises:
        ValueError:
            If a loaded record is not an EEE-format record.
    """
    cache_key = (backup_offsite, deduplicate)
    fingerprint = _results_fingerprint()
    cached = _RESULT_CACHE.get(cache_key)
    if cached is not None and cached[0] == fingerprint:
        return cached[1]

    _sync_results_from_bucket(backup_offsite=backup_offsite)
    read_fingerprint = _results_fingerprint()

    with action_progress(description="Loading local result files"):
        records = load_records_from_result_tree(results_dir=RESULTS_DIR)
    logger.info(f"Loaded {len(records):,} existing results from {RESULTS_DIR}.")

    if NEW_RESULTS_PATH.exists():
        new_records = load_records_from_jsonl_files(paths=[NEW_RESULTS_PATH])
        logger.info(f"Loaded {len(new_records):,} new results from staging file.")
        records.extend(new_records)

    # Canary duplicates must reach private scoring so immutable conflicts cannot be
    # hidden by ordinary storage-identity deduplication.
    canary_records = [record for record in records if is_canary_record(record)]
    ordinary_records = [record for record in records if not is_canary_record(record)]
    if deduplicate:
        ordinary_records = _dedup_by_storage_identity(records=ordinary_records)
    records = [*ordinary_records, *canary_records]

    for idx, record in enumerate(
        tqdm(records, desc="Validating result records"), start=1
    ):
        if not is_eee_record(record=record):
            raise ValueError(f"raw results record {idx:,} is not an EEE-format record.")

    # A refresh during the read must not label old records with newer file state.
    # Staging removal is the only intentional input change made by this load.
    stable_read = _results_fingerprint() == read_fingerprint
    if NEW_RESULTS_PATH.exists():
        NEW_RESULTS_PATH.unlink()

    if _HIDE_AUXILIARY_RESULTS:
        records = [
            record
            for record in records
            if not is_canary_record(record)
            and not _model_is_excluded(identity_from_eee_record(record)[0])
        ]
    final_fingerprint = _results_fingerprint()
    expected_fingerprint = (*read_fingerprint[:3], None)
    if stable_read and final_fingerprint == expected_fingerprint:
        _RESULT_CACHE[cache_key] = (final_fingerprint, records)
    else:
        _RESULT_CACHE.pop(cache_key, None)
    return records


def _dedup_by_storage_identity(
    records: list[dict[str, t.Any]],
) -> list[dict[str, t.Any]]:
    """Deduplicate records by canonical storage identity.

    Groups records by ``(model_id, dataset, validation_split, few_shot)`` and
    applies the shared semantic conflict policy. Identical evidence retains the
    stored record; newer evaluation evidence can replace it, while ambiguity raises.

    Args:
        records:
            List of EEE-format records, potentially with duplicates.

    Returns:
        Deduplicated list with one record per unique storage identity.
    """
    # Group by identity
    by_identity: dict[tuple[str, str, bool | None, bool | None], dict[str, t.Any]] = {}

    for record in records:
        identity = identity_from_eee_record(record=record)
        existing = by_identity.get(identity)
        if existing is None:
            by_identity[identity] = record
        else:
            by_identity[identity] = dedup_newer_record(
                record_a=existing, record_b=record
            )

    return list(by_identity.values())


def _model_is_excluded(model_name: str) -> bool:
    """Return whether a stored identity belongs to an excluded base model.

    Args:
        model_name:
            Stored model identity to check.

    Returns:
        Whether the identity matches an excluded base model.
    """
    return any(
        model_name == model_id
        or model_name.startswith(f"{model_id}@")
        or model_name.startswith(f"{model_id}#")
        for model_id in _EXCLUDED_MODELS
    )


def _results_fingerprint() -> tuple[object, ...]:
    """Describe local result and staging files for freshness checks.

    Returns:
        Resolved paths and stat fingerprints for result and staging files.
    """
    results_dir = RESULTS_DIR.resolve()
    staging_path = NEW_RESULTS_PATH.resolve()
    files = sorted(results_dir.glob("*/*.json")) if results_dir.exists() else []
    states = tuple(
        (
            str(path.resolve()),
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_mtime_ns,
            stat.st_ctime_ns,
        )
        for path in files
        if path.is_file()
        for stat in [path.stat()]
    )
    staging = None
    if staging_path.is_file():
        stat = staging_path.stat()
        staging = (
            str(staging_path),
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_mtime_ns,
            stat.st_ctime_ns,
        )
    return (str(results_dir), states, str(staging_path), staging)


def _sync_results_from_bucket(*, backup_offsite: bool = True) -> None:
    """Sync the HF results bucket into RESULTS_DIR and back it up.

    Performs an incremental fetch of the single EuroEval/results bucket into
    RESULTS_DIR (downloading only files not already present locally) and creates
    a backup of the synced per-record JSON files.

    Raises:
        FileNotFoundError:
            If sync fails and no local files exist.
    """
    with action_progress(description="Discovering and syncing result files"):
        download_missing_bucket_files()

    file_count = len(list(RESULTS_DIR.glob("*/*.json")))
    if file_count == 0:
        raise FileNotFoundError(
            "No results available. Sync failed and no local cache exists."
        )
    logger.info(f"Synced {file_count:,} result files to {RESULTS_DIR}.")

    backup_path = backup_results(offsite=backup_offsite)
    if backup_path:
        logger.info(f"Backup created at {backup_path}.")


load_raw_results.cache_clear = _clear_result_cache  # type: ignore[attr-defined]


def reset_leaderboard_result_filter() -> None:
    """Expose source records for a fresh processing pass."""
    global _EXCLUDED_MODELS, _HIDE_AUXILIARY_RESULTS  # noqa: PLW0603
    _EXCLUDED_MODELS = frozenset()
    _HIDE_AUXILIARY_RESULTS = False
    load_raw_results.cache_clear()
