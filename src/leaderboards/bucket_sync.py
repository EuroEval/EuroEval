"""Sync Hugging Face bucket for EuroEval results.

Uses the ``huggingface_hub`` package to sync the results bucket to the local
results directory. Also provides backup functionality.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import typing as t
from pathlib import Path
from typing import TypedDict

from dotenv import load_dotenv
from huggingface_hub import BucketFile, HfApi, list_bucket_tree
from huggingface_hub.errors import HfHubHTTPError
from tqdm.auto import tqdm

from .canonical_publication import BucketApi, CanonicalPublisher
from .constants import HF_RESULTS_BUCKET, RESULTS_DIR
from .contamination_canary import is_canary_record
from .eee_validation import has_public_scoring_mode, is_eee_record
from .evaluation_common import resolve_hf_token
from .records import strip_anchor
from .result_identity import (
    ResultIdentity,
    dedup_newer_record,
    identity_from_eee_record,
    identity_to_path,
    raise_on_collision,
    record_relative_path,
)

load_dotenv()

logger = logging.getLogger(__name__)


def _sort_key(record: dict) -> tuple[str, str]:
    """Extract sort key from a record for deterministic ordering.

    Args:
        record:
            A result record in EEE format.

    Returns:
        Tuple of (model_id, dataset) for sorting.
    """
    model_info = record.get("model_info", {})
    eval_lib = record.get("eval_library", {})
    additional = eval_lib.get("additional_details", {})
    model_id = model_info.get("id") or model_info.get("name", "")
    dataset = additional.get("dataset", "")
    return (model_id, dataset)


def merge_results(results_file: Path) -> int:
    """Merge per-record JSON tree into a single JSONL file.

    Reads all ``results/*/*.json`` files and existing records from the JSONL
    file itself, then writes a deduplicated JSONL file. Deduplication uses
    canonical result identity ``(model_id, dataset, validation_split, few_shot)``
    with newer records winning based on ``eval_library.version`` and
    ``retrieved_timestamp``.

    Args:
        results_file:
            Path to the merged JSONL file to write.

    Returns:
        Number of unique results written.

    Raises:
        ValueError: If the input JSONL file contains an ineligible scoring mode.
    """
    existing: dict[ResultIdentity, dict] = {}

    # PHASE 1: Read existing records from the JSONL file (if it exists)
    # This preserves results that haven't been synced to the tree yet
    if results_file.exists():
        logger.info(f"Reading existing records from {results_file}...")
        with results_file.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    logger.debug(
                        f"Skipping invalid JSONL line in {results_file}: {error}"
                    )
                    continue
                if isinstance(record, dict) and not has_public_scoring_mode(
                    record=record
                ):
                    raise ValueError(
                        "Cannot merge candidate log-likelihood into canonical results"
                    )
                try:
                    identity = identity_from_eee_record(record)
                    if identity not in existing:
                        existing[identity] = record
                    else:
                        # Deduplicate: keep newer record (tree records in Phase 2
                        # will override via dedup_newer_record)
                        existing[identity] = dedup_newer_record(
                            record_a=existing[identity], record_b=record
                        )
                except (json.JSONDecodeError, ValueError, KeyError, TypeError) as e:
                    logger.debug(f"Skipping invalid JSONL line in {results_file}: {e}")

    # PHASE 2: Read all record files from the tree
    if RESULTS_DIR.exists():
        for record_file in RESULTS_DIR.rglob("*.json"):
            if not record_file.is_file():
                continue
            try:
                record = json.loads(record_file.read_text(encoding="utf-8"))
                identity = identity_from_eee_record(record)
                if identity in existing:
                    existing[identity] = dedup_newer_record(
                        record_a=existing[identity], record_b=record
                    )
                else:
                    existing[identity] = record
            except (json.JSONDecodeError, ValueError, KeyError) as e:
                logger.debug(f"Skipping invalid record {record_file}: {e}")

    if not existing:
        logger.warning("No results found to merge")
        return 0

    remove_empty_json_files(RESULTS_DIR)
    results_file.parent.mkdir(parents=True, exist_ok=True)
    with results_file.open("w", encoding="utf-8") as f:
        for record in sorted(existing.values(), key=_sort_key):
            f.write(json.dumps(record) + "\n")
    return len(existing)


def remove_empty_json_files(results_dir: Path) -> list[str]:
    """Find and delete empty JSON files (0 bytes).

    Scans recursively for all *.json files and removes any with zero size.

    Args:
        results_dir:
            Directory to scan for empty JSON files.

    Returns:
        List of relative paths that were deleted.
    """
    deleted: list[str] = []
    for json_file in results_dir.rglob("*.json"):
        if json_file.is_file() and json_file.stat().st_size == 0:
            logger.info(f"Removing empty file {json_file}")
            json_file.unlink()
            deleted.append(str(json_file.relative_to(results_dir)))
    if deleted:
        logger.info(f"Deleted {len(deleted)} empty JSON file(s).")
    return deleted


def sync_bucket(ignore_sizes: bool = False, delete_empty: bool = True) -> None:
    """Sync HF results bucket into the local results directory.

    Before sync, reads all local record files into memory keyed by relative path.
    Canonical bucket content refreshes shared paths; local-only files are restored.
    Path collisions between distinct identities raise an error.

    Args:
        ignore_sizes (optional):
            Retained for backwards compatibility; generation hashes determine
            freshness. Defaults to False.
        delete_empty (optional):
            When True, scan both local directory and bucket for 0-byte JSON
            files and delete them. Defaults to True.

    Raises:
        RuntimeError:
            If no Hugging Face token is available.
        HfHubHTTPError:
            If the bucket sync operation fails.
    """
    del ignore_sizes
    hf_token = resolve_hf_token()
    if not hf_token:
        raise RuntimeError(
            "HF_TOKEN not set. Cannot sync results from Hugging Face bucket. "
            "Run 'hf auth login' or set the HF_TOKEN environment variable."
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    class LocalRecordData(TypedDict):
        """Raw file content and parsed record for one local result."""

        raw: bytes
        record: dict

    # Read all local record files into memory before sync, keyed by relative path
    local_before: dict[str, LocalRecordData] = {}
    if RESULTS_DIR.exists():
        for local_file in RESULTS_DIR.rglob("*.json"):
            if not local_file.is_file():
                continue
            rel_path = str(local_file.relative_to(RESULTS_DIR))
            try:
                raw_bytes = local_file.read_bytes()
                record = json.loads(raw_bytes.decode("utf-8"))
                local_before[rel_path] = {"raw": raw_bytes, "record": record}
            except (json.JSONDecodeError, ValueError) as e:
                logger.debug(f"Skipping invalid local file {local_file}: {e}")

    logger.info(f"Syncing bucket {HF_RESULTS_BUCKET} -> {RESULTS_DIR}...")
    try:
        download_missing_bucket_files()
    except HfHubHTTPError as e:
        logger.error(f"Bucket sync failed: {e}")
        raise

    # Reconcile after sync: ensure union of local-before and bucket is lossless
    for rel_path, local_data in local_before.items():
        file_path = RESULTS_DIR / rel_path
        local_record = local_data["record"]
        local_raw = local_data["raw"]

        if not file_path.exists():
            # Local-only file was removed by sync - restore it
            logger.info(f"Restoring local-only file {file_path}")
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_bytes(local_raw)
        else:
            # File exists in both - compare by identity
            try:
                bucket_record = json.loads(file_path.read_text(encoding="utf-8"))
                local_identity = identity_from_eee_record(local_record)
                bucket_identity = identity_from_eee_record(bucket_record)
            except ValueError as e:
                # Identity extraction failed - log and skip
                logger.warning(
                    f"Skipping file {file_path} due to invalid identity: {e}"
                )
                continue

            if local_identity == bucket_identity:
                # Canonical bucket content wins for shared paths; local-only files
                # were restored above and remain available for later publication.
                continue
            else:
                # Different identity at same path - collision!
                raise_on_collision(local_identity, bucket_identity)

    # Clean up empty JSON files locally
    if delete_empty:
        remove_empty_json_files(RESULTS_DIR)

    # Optionally clean up empty files in the bucket
    if delete_empty:
        _cleanup_empty_bucket_files(hf_token)

    logger.info(f"Synced bucket {HF_RESULTS_BUCKET}.")


def _cleanup_empty_bucket_files(hf_token: str) -> None:
    """Delete 0-byte JSON files from the Hugging Face bucket.

    Lists all files in the bucket, identifies empty JSON files by size,
    and removes them via batch operation.

    Args:
        hf_token:
            Hugging Face authentication token.
    """
    api = HfApi()
    empty_files: list[str] = []

    try:
        # List all files in the bucket
        files = list_bucket_tree(
            bucket_id=HF_RESULTS_BUCKET, token=hf_token, recursive=True
        )
        for file_info in files:
            # Check if it's a JSON file with size 0
            if isinstance(file_info, BucketFile):
                if file_info.path.endswith(".json") and file_info.size == 0:
                    empty_files.append(file_info.path)
            elif isinstance(file_info, dict):
                # Handle dict format if API returns that
                path = str(file_info.get("path", ""))
                size = file_info.get("size", 0)
                if path.endswith(".json") and size == 0:
                    empty_files.append(path)
    except HfHubHTTPError as e:
        logger.error(f"Failed to list bucket files: {e}")
        return

    if empty_files:
        logger.info(f"Found {len(empty_files)} empty file(s) in bucket, deleting...")
        try:
            publisher = CanonicalPublisher(
                api=t.cast(BucketApi, api), token=hf_token, bucket=HF_RESULTS_BUCKET
            )
            with publisher.session() as session:
                session.delete_empty(paths=empty_files)
            logger.info(f"Deleted {len(empty_files)} empty file(s) from bucket.")
        except HfHubHTTPError as e:
            logger.error(f"Failed to delete empty bucket files: {e}")


def download_missing_bucket_files() -> int:
    """Refresh changed, canonical result records from the Hugging Face bucket.

    Only canonical per-record JSON files are considered. All downloaded files
    are validated before any local file is replaced, and the generation
    manifest is committed only after successful replacement.

    Returns:
        The number of files downloaded and installed.

    Raises:
        RuntimeError:
            If no Hugging Face token is available.
        ValueError:
            If a downloaded result is invalid or does not match its bucket path.
    """
    hf_token = resolve_hf_token()
    if not hf_token:
        raise RuntimeError(
            "HF_TOKEN not set. Cannot sync results from Hugging Face bucket. "
            "Run 'hf auth login' or set the HF_TOKEN environment variable."
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    manifest_path = RESULTS_DIR.parent / ".results-bucket-manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            manifest = {}
    except (OSError, json.JSONDecodeError):
        manifest = {}

    logger.info(f"Listing bucket {HF_RESULTS_BUCKET} to find changed files...")
    root = RESULTS_DIR.resolve()
    to_download: list[tuple[BucketFile, Path]] = []
    next_manifest: dict[str, str] = {}
    entries = api.list_bucket_tree(HF_RESULTS_BUCKET, recursive=True, token=hf_token)
    for entry in tqdm(entries, desc="Listing results bucket", unit="file"):
        if not isinstance(entry, BucketFile):
            continue
        relative_path = Path(entry.path)
        if (
            relative_path.is_absolute()
            or relative_path.suffix != ".json"
            or len(relative_path.parts) < 2
            or relative_path.parts[0] == "_history"
            or ".." in relative_path.parts
            or len(relative_path.parts) != 2
            or not relative_path.name.endswith(
                (
                    "__val__fewshot.json",
                    "__val__zeroshot.json",
                    "__val__none.json",
                    "__test__fewshot.json",
                    "__test__zeroshot.json",
                    "__test__none.json",
                    "__none__fewshot.json",
                    "__none__zeroshot.json",
                    "__none__none.json",
                )
            )
        ):
            continue
        try:
            local_path = RESULTS_DIR / relative_path
            local_path.resolve().relative_to(root)
        except ValueError:
            continue
        fingerprint = str(getattr(entry, "xet_hash", None) or "")
        if not fingerprint:
            fingerprint = str(getattr(entry, "blob_id", None) or "")
        if getattr(entry, "size", None) == 0:
            continue
        # Record identity is checked against this canonical path after download.
        next_manifest[entry.path] = fingerprint
        if (
            not local_path.is_file()
            or not fingerprint
            or manifest.get(entry.path) != fingerprint
        ):
            to_download.append((entry, local_path))

    pending: list[tuple[str | BucketFile, str | Path]] = []
    temporary_paths: list[Path] = []
    try:
        for entry, destination in to_download:
            destination.parent.mkdir(parents=True, exist_ok=True)
            handle = tempfile.NamedTemporaryFile(
                dir=destination.parent, prefix=f".{destination.name}.", delete=False
            )
            temporary = Path(handle.name)
            handle.close()
            temporary_paths.append(temporary)
            pending.append((entry, temporary))
        if pending:
            api.download_bucket_files(
                bucket_id=HF_RESULTS_BUCKET, files=pending, token=hf_token
            )

        for (entry, destination), temporary in zip(to_download, temporary_paths):
            if not temporary.is_file() or temporary.stat().st_size == 0:
                raise ValueError(f"Bucket download missing or empty: {entry.path}")
            _validate_downloaded_record(entry=entry, temporary=temporary)

        install_downloads = [
            _download_should_replace(destination=destination, temporary=temporary)
            for (_, destination), temporary in zip(to_download, temporary_paths)
        ]

        for (_, destination), temporary, install in zip(
            to_download, temporary_paths, install_downloads
        ):
            if install:
                os.replace(temporary, destination)

        manifest_tmp = manifest_path.with_name(f".{manifest_path.name}.tmp")
        manifest_tmp.write_text(
            json.dumps(next_manifest, sort_keys=True), encoding="utf-8"
        )
        os.replace(manifest_tmp, manifest_path)
    finally:
        for temporary in temporary_paths:
            temporary.unlink(missing_ok=True)

    return len(to_download)


def _download_should_replace(*, destination: Path, temporary: Path) -> bool:
    """Return whether a staged bucket record wins against its local file.

    Args:
        destination: Existing canonical local destination.
        temporary: Validated staged bucket file.

    Returns:
        Whether the staged file should replace the destination.
    """
    if not destination.is_file():
        return True
    try:
        current = json.loads(destination.read_text(encoding="utf-8"))
        if not isinstance(current, dict) or not is_eee_record(record=current):
            return True
        current_identity = identity_from_eee_record(current)
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        # A valid, freshly validated remote record repairs a corrupt local cache.
        return True

    incoming = json.loads(temporary.read_text(encoding="utf-8"))
    incoming_identity = identity_from_eee_record(incoming)
    if current_identity != incoming_identity:
        raise_on_collision(current_identity, incoming_identity)
    return dedup_newer_record(record_a=current, record_b=incoming) is incoming


def _validate_downloaded_record(*, entry: BucketFile, temporary: Path) -> None:
    """Validate a staged bucket record before any installation.

    Args:
        entry: The corresponding bucket tree entry.
        temporary: Local staged record bytes.

    Raises:
        ValueError: If the staged record is malformed or mismatches its path.
    """
    record = json.loads(temporary.read_text(encoding="utf-8"))
    if not isinstance(record, dict):
        raise ValueError(f"Bucket result is not an object: {entry.path}")
    if not is_eee_record(record=record):
        raise ValueError(f"Bucket result is not an EEE record: {entry.path}")
    if not _record_matches_bucket_path(record=record, bucket_path=entry.path):
        raise ValueError(f"Bucket result identity does not match path: {entry.path}")


def _record_matches_bucket_path(record: dict, bucket_path: str) -> bool:
    """Check canonical and exact historical anchor-serialised paths.

    Args:
        record:
            The downloaded result record.
        bucket_path:
            The relative path reported by the bucket.

    Returns:
        Whether the path is canonical or the record's exact historical path.
    """
    identity = identity_from_eee_record(record)
    accepted_paths = {identity_to_path(identity=identity).as_posix()}
    model_info = record.get("model_info")
    if isinstance(model_info, dict):
        raw_model_id = model_info.get("id") or model_info.get("name")
        if (
            isinstance(raw_model_id, str)
            and strip_anchor(raw_model_id) != raw_model_id
            and strip_anchor(raw_model_id) == identity[0]
        ):
            accepted_paths.add(
                record_relative_path(
                    model_id=raw_model_id,
                    dataset=identity[1],
                    validation_split=identity[2],
                    few_shot=identity[3],
                ).as_posix()
            )
    return Path(bucket_path).as_posix() in accepted_paths


def upload_results_to_bucket(results_file: Path) -> None:
    """Upload local results to the Hugging Face results bucket.

    Reads the merged JSONL file, converts to per-record JSON tree layout
    (one file per logical result at
    ``results/<sanitise(model_id)>/<dataset>__<split>__<shot>.json``),
    then syncs to the bucket. Records without a valid model are dropped.

    Args:
        results_file:
            Path to the merged results file (JSONL format).

    Raises:
        RuntimeError:
            If no Hugging Face token is available.
        ValueError:
            If the input JSONL file contains an ineligible scoring mode.
    """
    hf_token = resolve_hf_token()
    if not hf_token:
        raise RuntimeError(
            "HF_TOKEN not set. Cannot upload results to Hugging Face bucket. "
            "Run 'hf auth login' or set the HF_TOKEN environment variable."
        )

    if not results_file.exists():
        logger.warning(
            f"Results file {results_file} does not exist. Nothing to upload."
        )
        return

    # PHASE 1: Parse ALL input records and build the COMPLETE path→identity map.
    # raise_on_collision is called for any distinct-identity path collision BEFORE
    # any filesystem mutation. On collision, RESULTS_DIR is left untouched.
    logger.info(f"Reading results from {results_file}...")
    # rel_path -> (identity, record) for writing after validation
    path_record_map: dict[str, tuple[ResultIdentity, dict]] = {}
    with results_file.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except (json.JSONDecodeError, KeyError) as e:
                logger.debug(f"Skipping invalid JSON: {e}")
                continue

            if not isinstance(record, dict) or is_canary_record(record):
                continue
            if not has_public_scoring_mode(record=record):
                raise ValueError(
                    "Cannot admit candidate log-likelihood to canonical storage"
                )

            try:
                identity = identity_from_eee_record(record)
            except ValueError as e:
                logger.debug(f"Skipping record with invalid identity: {e}")
                continue

            record_path = RESULTS_DIR / identity_to_path(identity)
            rel_path = str(record_path.relative_to(RESULTS_DIR))

            # Distinct identities cannot share a path; matching identities use the
            # same automatic policy as the bucket and local merge paths.
            if rel_path in path_record_map:
                existing_identity, existing_record = path_record_map[rel_path]
                raise_on_collision(existing_identity, identity)
                record = dedup_newer_record(record_a=existing_record, record_b=record)
            path_record_map[rel_path] = (identity, record)

    if not path_record_map:
        logger.warning("No valid results found to upload.")
        return

    # Preserve exact pre-transform source observations for metadata tie handling.
    source_bytes: dict[ResultIdentity, bytes] = {}
    for rel_path, (identity, _) in path_record_map.items():
        original = RESULTS_DIR / rel_path
        if original.is_file():
            source_bytes[identity] = original.read_bytes()

    records: list[bytes] = []
    sources: dict[ResultIdentity, bytes] = {}
    for _, (identity, record) in path_record_map.items():
        records.append(
            json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
        )
        if identity in source_bytes:
            sources[identity] = source_bytes[identity]
    publisher = CanonicalPublisher(
        api=t.cast(BucketApi, HfApi()), token=hf_token, bucket=HF_RESULTS_BUCKET
    )
    publisher.prepare(records=records, sources=sources)

    # Remove stale ROOT-level *.jsonl artefacts only after checkpoint success.
    for jsonl_file in RESULTS_DIR.glob("*.jsonl"):
        if jsonl_file.is_file():
            logger.info(f"Removing stale jsonl file {jsonl_file}")
            jsonl_file.unlink()

    written_files: list[tuple[str | Path | bytes, str]] = []
    for rel_path, (_, record) in path_record_map.items():
        # Use canonical JSON serialization
        new_content = json.dumps(record, sort_keys=True, separators=(",", ":"))
        if not new_content.strip():
            logger.warning(f"Skipping empty record for {rel_path}")
            continue

        record_path = RESULTS_DIR / rel_path
        record_path.parent.mkdir(parents=True, exist_ok=True)
        record_path.write_text(new_content, encoding="utf-8")
        if record_path.stat().st_size > 0:
            written_files.append((record_path, rel_path))

    logger.info(
        "Wrote %d record files to %s, uploading to bucket...",
        len(written_files),
        RESULTS_DIR,
    )
    with publisher.session() as session:
        session.publish(records=records, sources=sources)
    logger.info(f"Published {len(records)} results to bucket {HF_RESULTS_BUCKET}.")
