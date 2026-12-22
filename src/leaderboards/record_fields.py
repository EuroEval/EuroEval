"""Accessors for fields on EEE result records."""

from __future__ import annotations

import json
import math
import re
import typing as t

from euroeval.date_utils import normalise_release_date

from .records import get_bool_field, get_record_hash, is_few_shot_record


def _metadata_richness_score(record: dict) -> int:
    """Count known metadata fields for diagnostics only.

    This score is not used to choose between leaderboard-equivalent rows.

    Args:
        record:
            A result record in EEE format.

    Returns:
        An integer score: +1 for each non-default metadata field found among
        ``commercially_licensed``, ``open``, ``merge``, ``trained_from_scratch``,
        ``generative_type``, ``model_url``, and ``release_date``.
    """
    additional = record.get("model_info", {}).get("additional_details", {})
    score = 0

    # commercially_licensed: non-null (explicit False is known metadata)
    if additional.get("commercially_licensed") is not None:
        score += 1

    # open: non-null
    if additional.get("open") is not None:
        score += 1

    # merge: non-null (explicit False is known metadata)
    if additional.get("merge") is not None:
        score += 1

    # trained_from_scratch: non-null
    if additional.get("trained_from_scratch") is not None:
        score += 1

    # generative_type: non-null
    if additional.get("generative_type") is not None:
        score += 1

    # model_url: non-null
    if additional.get("model_url") is not None:
        score += 1

    # release_date: valid ISO date
    if normalise_release_date(additional.get("release_date")) is not None:
        score += 1

    return score


def deduplicate_records(records: list[dict[str, t.Any]]) -> list[dict[str, t.Any]]:
    """Deduplicate leaderboard-equivalent records without metadata ranking.

    Storage-identity conflict resolution is handled before this function. Distinct
    storage identities can share a leaderboard row, so neither metadata count nor
    library version is a safe basis for choosing between them. The first record for
    each hash is retained. Output is ordered by hash for stable downstream files.

    Args:
        records:
            The records to deduplicate. Every record must carry a dataset (so
            that hashing succeeds).

    Returns:
        The deduplicated records, ordered by hash. Note that
        ``get_record_hash`` raises ``ValueError`` if any record has no dataset.
    """
    best: dict[str, dict[str, t.Any]] = {}
    for record in records:
        hash_value = get_record_hash(record=record)
        best.setdefault(hash_value, record)
    return [best[hash_value] for hash_value in sorted(best)]


def get_few_shot(record: dict) -> bool:
    """Get the few-shot flag from an EEE record.

    Args:
        record:
            A result record in EEE format.

    Returns:
        The few_shot boolean value, defaulting to True.
    """
    return is_few_shot_record(record)


def get_num_failed_instances(record: dict) -> int | None:
    """Get the number of failed instances from an EEE record.

    The count is stored per evaluation result at
    ``score_details.details.num_failed_instances`` and is identical across the
    primary/secondary metric entries of a dataset, so the first parseable value
    is returned.

    Args:
        record:
            A result record in EEE format.

    Returns:
        The number of failed instances, or None if not found or unparseable.
    """
    eval_results = record.get("evaluation_results", [])
    if not isinstance(eval_results, list):
        return None
    for er in eval_results:
        if not isinstance(er, dict):
            continue
        score_details = er.get("score_details", {})
        if not isinstance(score_details, dict):
            continue
        details = score_details.get("details", {})
        if not isinstance(details, dict) or "num_failed_instances" not in details:
            continue
        try:
            count = int(float(details["num_failed_instances"]))
        except (TypeError, ValueError):
            continue
        if count < 0:
            continue
        return count
    return None


def get_raw_results(record: dict) -> list[object] | None:
    """Get the raw per-iteration results from an EEE record.

    The raw results live in ``eval_library.additional_details.raw_results`` as a
    JSON string (or, occasionally, an already-parsed list).

    Args:
        record:
            A result record in EEE format.

    Returns:
        The raw result entries, or None if absent or not a decodable list.
    """
    additional = record.get("eval_library", {}).get("additional_details", {})
    raw = additional.get("raw_results")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return None
    if isinstance(raw, list):
        return raw
    return None


def get_task(record: dict) -> str | None:
    """Get the task name from an EEE record.

    Args:
        record:
            A result record in EEE format.

    Returns:
        The task name, or None if not found.
    """
    return record.get("eval_library", {}).get("additional_details", {}).get("task")


def get_total_scores(record: dict) -> dict[str, float] | None:
    """Get the aggregated total scores from an EEE record.

    Scores are aggregated from ``evaluation_results``, keyed by their
    ``evaluation_name`` (e.g. ``"test_mcc"``). Ignore booleans, malformed
    values and non-finite scores without discarding other metrics.

    Args:
        record:
            A result record in EEE format.

    Returns:
        Dict mapping score names to values, or None if not found.
    """
    scores: dict[str, float] = {}
    eval_results = record.get("evaluation_results", [])
    if not isinstance(eval_results, list):
        return None
    for er in eval_results:
        if not isinstance(er, dict):
            continue
        name = er.get("evaluation_name")
        score_details = er.get("score_details")
        if not isinstance(name, str) or not name or not isinstance(score_details, dict):
            continue
        score = score_details.get("score")
        if isinstance(score, bool) or score is None:
            continue
        try:
            value = float(score)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(value):
            scores[name] = value
    return scores if scores else None


def get_validation_split(record: dict) -> bool:
    """Get the validation-split flag from an EEE record.

    Args:
        record:
            A result record in EEE format.

    Returns:
        The validation_split boolean value, defaulting to False.
    """
    return get_bool_field(record, "validation_split", False)


def get_version(record: dict) -> str | None:
    """Get the EuroEval version from an EEE record.

    Args:
        record:
            A result record in EEE format.

    Returns:
        The ``eval_library.version`` string with any ``.dev`` suffix stripped,
        or None if not found.
    """
    version = record.get("eval_library", {}).get("version")
    if version:
        return re.sub(r"\.dev\d*$", "", version)
    return None
