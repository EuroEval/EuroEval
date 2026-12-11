"""Validation and report construction for volunteer-result review."""

from __future__ import annotations

import collections.abc as c
import hashlib
import json
import math
import os
import re
import typing as t
from pathlib import Path

from packaging.version import InvalidVersion, Version

from euroeval.canary_evidence import evidence_from_dict
from leaderboards.constants import HF_RESULTS_BUCKET
from leaderboards.eee_validation import is_eee_record
from leaderboards.result_identity import (
    ResultIdentity,
    identity_from_eee_record,
    identity_to_path,
    raise_on_collision,
)

from .review_models import JsonObject, ReviewError, ReviewReport, ValidatedRecord
from .review_storage import BucketStore, content_digest
from .types import PROTOCOL_VERSION

_VERSION_SUFFIX_RE = re.compile(r"\.dev\d*$")


def load_scope_policy() -> JsonObject:
    """Load the deployed override or generated volunteer scope policy.

    Returns:
        The trusted scope policy object.

    Raises:
        ReviewError:
            If the configured policy is not valid JSON.
    """
    configured = os.environ.get("VOLUNTEER_SCOPE_POLICY_JSON")
    if configured is not None:
        return load_object(content=configured.encode("utf-8"), context="scope policy")
    path = Path(__file__).parents[2] / "api" / "worker" / "scope-policy.json"
    if not path.is_file():
        raise ReviewError(f"Generated scope policy is missing: {path}")
    return load_object(content=path.read_bytes(), context=str(path))


def load_object(content: bytes, context: str) -> JsonObject:
    """Decode UTF-8 JSON bytes and require a JSON object.

    Args:
        content: UTF-8 encoded JSON bytes.
        context: Object description used in validation errors.

    Returns:
        The decoded JSON object.

    Raises:
        ReviewError: If the bytes are invalid UTF-8/JSON or decode to a non-object.
    """
    try:
        value = json.loads(content.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ReviewError(f"{context} is not valid UTF-8 JSON") from error
    if not isinstance(value, dict):
        raise ReviewError(f"{context} must contain a JSON object")
    return value


def validate_manifest(
    manifest: JsonObject, store: BucketStore, scope_policy: JsonObject
) -> ReviewReport:
    """Validate one manifest and select the exact alternative it matches.

    Args:
        manifest:
            Candidate volunteer submission manifest.
        store:
            Storage backend containing staged result bytes.
        scope_policy:
            Maintainer-trusted volunteer scope policy.

    Returns:
        Independently validated review evidence.

    Raises:
        ReviewError:
            If protocol, provenance, scope, result, or audit metadata is
            malformed or inconsistent.
    """
    submission_id, issue_number, contributor, language = manifest_summary(manifest)
    if manifest.get("protocol_version") != PROTOCOL_VERSION:
        raise ReviewError("Manifest has an unsupported protocol_version")
    model = _required_object(manifest, "model")
    model_id = _required_string(model, "id")
    revision = _required_string(model, "revision")
    euroeval_version = _required_string(manifest, "euroeval_version")
    _required_string(manifest, "language_group")
    model_type = _required_string(manifest, "model_type")
    if model_type not in {"encoder", "generative"}:
        raise ReviewError("Manifest model_type is unsupported")
    for field in ("worker_version", "image_digest", "created_at"):
        _required_string(manifest, field)
    expected_scope = _required_object(manifest, "expected_scope")
    _required_string(expected_scope, "policy_version")
    expected_sets = _validate_scope_policy(
        manifest=manifest, expected_scope=expected_scope, scope_policy=scope_policy
    )
    modern_mixed = isinstance(manifest.get("reused_results"), list)
    _validate_covered_records(manifest=manifest, scope=expected_scope, store=store)
    raw_count = expected_scope.get("count")
    if raw_count is not None and (
        isinstance(raw_count, bool) or not isinstance(raw_count, int) or raw_count <= 0
    ):
        raise ReviewError("Manifest expected-scope count is inconsistent")
    raw_results = manifest.get("results")
    reused = manifest.get("reused_results", [])
    if not isinstance(raw_results, list) or not isinstance(reused, list):
        raise ReviewError("Manifest result collections must be lists")
    if not raw_results and not reused:
        raise ReviewError("Manifest results must be a non-empty list")
    paths: list[str] = []
    for entry in raw_results:
        if not isinstance(entry, dict):
            raise ReviewError("Manifest result entry must be an object")
        digest = _required_string(entry, "digest")
        path = _required_string(entry, "path")
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ReviewError(f"Invalid SHA256 digest in {path}")
        if path != f"volunteer/submissions/{submission_id}/results/{digest}.json":
            raise ReviewError("Staged result path is not canonical for this submission")
        paths.append(path)
    contents = store.read_many(bucket=store.staging_bucket, paths=paths)
    records = tuple(
        _validate_result_entry(
            entry=entry,
            content=contents[path],
            submission_id=submission_id,
            model_id=model_id,
            revision=revision,
            language=language,
            euroeval_version=euroeval_version,
            model_type=model_type,
        )
        for entry, path in zip(raw_results, paths, strict=True)
    )
    reused_records = _validate_reused_entries(
        entries=reused,
        store=store,
        model_id=model_id,
        revision=revision,
        language=language,
        euroeval_version=euroeval_version,
        model_type=model_type,
    )
    records = (*records, *reused_records)
    actual = tuple(record.identity for record in records)
    raise_on_identity_collisions(actual)
    ordinary_actual = tuple(
        identity
        for identity in actual
        if not (
            identity[1] == "contamination-canary"
            or identity[1].startswith("contamination-canary-")
        )
    )
    canary_actual = tuple(
        identity for identity in actual if identity not in ordinary_actual
    )
    actual_suffixes = tuple(
        json.dumps(identity[1:], ensure_ascii=False, separators=(",", ":"))
        for identity in ordinary_actual
    )
    canonical_covered = _string_list(
        manifest.get("canonical_covered_identity_suffixes", []),
        "Canonical covered identities",
    )
    _validate_covered_records(
        manifest=manifest,
        scope={
            "covered_identity_suffixes": canonical_covered,
            "mutable_main": modern_mixed,
        },
        store=store,
    )
    actual_set = set(actual_suffixes) | set(canonical_covered)
    matched = _match_actual_scope(
        manifest=manifest,
        expected_sets=expected_sets,
        actual_set=actual_set,
        modern_mixed=modern_mixed,
    )
    canary_instruction = manifest.get("contamination_canary")
    canary_required = (
        isinstance(canary_instruction, dict)
        and canary_instruction.get("status") == "required"
    )
    expected_canary_count = 1 if canary_required else 0
    if (
        matched is None
        or len(actual_suffixes) + len(canonical_covered) != len(actual_set)
        or len(canary_actual) != expected_canary_count
    ):
        raise ReviewError("Manifest expected and actual canonical identities differ")
    expected = _expected_identities(value=list(matched), model_id=model_id)
    canonical_identities = (
        _expected_identities(value=canonical_covered, model_id=model_id)
        if canonical_covered
        else ()
    )
    if set(ordinary_actual) | set(canonical_identities) != set(expected):
        raise ReviewError("Manifest expected and actual canonical identities differ")
    if raw_count is not None and raw_count != len(matched):
        raise ReviewError("Manifest expected-scope count is inconsistent")
    raw_matched = manifest.get("matched_identity_suffixes")
    if raw_matched is not None:
        matched_sets = _identity_suffix_sets(
            value={"allowed_identity_suffix_sets": [raw_matched]},
            context="Manifest matched scope",
        )
        if len(matched_sets) != 1 or set(matched_sets[0]) != actual_set:
            raise ReviewError("Manifest matched scope differs from actual identities")
    automated = _required_object(manifest, "automated_checks")
    if automated.get("result_count") != len(records):
        raise ReviewError("Manifest automated result_count is inconsistent")
    if automated.get("identities_unique") is not True:
        raise ReviewError("Manifest does not assert unique identities")
    failed_instances = sum(_failed_instance_count(record.content) for record in records)
    claimed_failures = automated.get("failed_instances")
    if claimed_failures is not None and (
        isinstance(claimed_failures, bool)
        or not isinstance(claimed_failures, int)
        or claimed_failures != failed_instances
    ):
        raise ReviewError("Manifest failed_instances count is inconsistent")
    all_warnings = {warning for record in records for warning in record.warnings}
    all_warnings.update(_string_list(automated.get("warnings"), "automated warnings"))
    if failed_instances:
        all_warnings.add(f"{failed_instances} failed instances (informational)")
    warnings = sorted(all_warnings)
    provenance = {
        key: manifest[key]
        for key in (
            "model_type",
            "language_group",
            "worker_version",
            "image_digest",
            "hardware",
            "created_at",
        )
        if key in manifest
    }
    return ReviewReport(
        submission_id=submission_id,
        issue_number=issue_number,
        contributor=contributor,
        model_id=model_id,
        model_revision=revision,
        language=language,
        euroeval_version=euroeval_version,
        provenance=provenance,
        expected_identities=expected,
        records=records,
        canonical_observations=(),
        plan_fingerprint="",
        warnings=tuple(warnings),
        checks=(
            "manifest protocol and schema",
            "exact UTF-8 SHA256 digests",
            "EEE schema and metadata",
            "canonical identities and expected scope",
            "model, language, and version consistency",
        ),
    )


def _expected_identities(value: object, model_id: str) -> tuple[ResultIdentity, ...]:
    """Decode one complete identity-suffix alternative for the report.

    Args:
        value:
            A complete list of canonical identity suffixes.
        model_id:
            Model identifier prefixed to every expected identity.

    Returns:
        Canonical identities represented by the alternative.

    Raises:
        ReviewError:
            If an identity suffix is malformed or duplicated.
    """
    if not isinstance(value, list) or not value:
        raise ReviewError(
            "Manifest expected identity suffixes must be a non-empty list"
        )
    identities: list[ResultIdentity] = []
    for suffix in value:
        parsed = _json_value(suffix, "expected identity suffix")
        if (
            not isinstance(parsed, list)
            or len(parsed) != 3
            or not isinstance(parsed[0], str)
        ):
            raise ReviewError("Expected identity suffix is malformed")
        split = _nullable_bool(parsed[1], "expected validation split")
        shot = _nullable_bool(parsed[2], "expected few-shot value")
        identities.append((model_id, parsed[0], split, shot))
    if len(set(identities)) != len(identities):
        raise ReviewError("Expected identities are not unique")
    return tuple(identities)


def _json_value(value: object, context: str) -> object:
    """Decode a JSON string, leaving non-string values unchanged.

    Args:
        value: Value to decode when it is a string.
        context: Description used in invalid-JSON errors.

    Returns:
        The decoded JSON value, or ``value`` unchanged when it is not a string.

    Raises:
        ReviewError: If a string is not valid JSON.
    """
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError as error:
        raise ReviewError(f"{context} contains invalid JSON") from error


def _nullable_bool(value: object, context: str) -> bool | None:
    """Validate and return a boolean or null value.

    Args:
        value: Value to validate.
        context: Description used in the validation error.

    Returns:
        ``value`` when it is a boolean or ``None``.

    Raises:
        ReviewError: If ``value`` is neither a boolean nor ``None``.
    """
    if value is None or isinstance(value, bool):
        return value
    raise ReviewError(f"{context} must be boolean or null")


def _failed_instance_count(content: bytes) -> int:
    """Count failed samples once per raw evaluation iteration.

    Args:
        content:
            Immutable validated EEE record bytes.

    Returns:
        The raw failed-sample count, or the first aggregate metric count for
        legacy records that do not include per-iteration failure lists.

    Raises:
        ReviewError:
            If the record has invalid bytes or inconsistent aggregate failure data.
    """
    record = load_object(content=content, context="staged result")
    library = t.cast(JsonObject, record["eval_library"])
    details = t.cast(JsonObject, library["additional_details"])
    raw = _json_value(details.get("raw_results"), "raw_results")
    iterations = t.cast(list[object], raw)
    raw_counts: list[int] = []
    for iteration in iterations:
        iteration_counts = _nested_failure_counts(value=iteration)
        if iteration_counts:
            raw_counts.append(max(iteration_counts))
    claims = [
        value[key]
        for value in (record, details)
        for key in ("num_failed_instances", "failed_instances")
        if key in value
    ]
    for item in t.cast(list[object], record.get("evaluation_results", [])):
        if not isinstance(item, dict):
            continue
        value = t.cast(
            JsonObject, t.cast(JsonObject, item).get("score_details", {})
        ).get("details", {})
        if isinstance(value, dict) and "num_failed_instances" in value:
            claims.append(value["num_failed_instances"])
    parsed_claims: list[int] = []
    for claim in claims:
        if isinstance(claim, bool):
            raise ReviewError("Record aggregate failed_instances count is invalid")
        if isinstance(claim, list):
            parsed = len(claim)
        elif isinstance(claim, (int, float, str)):
            try:
                numeric_claim = float(claim)
                parsed = int(numeric_claim)
            except (TypeError, ValueError, OverflowError):
                raise ReviewError(
                    "Record aggregate failed_instances count is invalid"
                ) from None
            if numeric_claim != parsed:
                raise ReviewError("Record aggregate failed_instances count is invalid")
        else:
            raise ReviewError("Record aggregate failed_instances count is invalid")
        if parsed < 0:
            raise ReviewError("Record aggregate failed_instances count is invalid")
        parsed_claims.append(parsed)
    count = (
        sum(raw_counts) if raw_counts else (parsed_claims[0] if parsed_claims else 0)
    )
    if any(claim != count for claim in parsed_claims):
        raise ReviewError("Record aggregate failed_instances count is inconsistent")
    return count


def _nested_failure_counts(value: object) -> list[int]:
    """Collect raw failed-instance counts from nested iteration data.

    Args:
        value:
            One raw evaluation iteration or a nested value within it.

    Returns:
        Counts represented by ``failed_instances`` fields.

    Raises:
        ReviewError:
            If a raw failed-instance representation is malformed.
    """
    if isinstance(value, list):
        return [count for item in value for count in _nested_failure_counts(item)]
    if not isinstance(value, dict):
        return []
    counts: list[int] = []
    for key, nested in value.items():
        if key == "failed_instances":
            failures = _json_value(nested, "failed_instances")
            count = (
                failures
                if isinstance(failures, int) and not isinstance(failures, bool)
                else (len(failures) if isinstance(failures, list) else None)
            )
            if count is None or count < 0:
                raise ReviewError("Record failed_instances count is invalid")
            counts.append(count)
        else:
            counts.extend(_nested_failure_counts(nested))
    return counts


def _identity_suffix_sets(
    value: object, context: str, *, allow_legacy: bool = False
) -> tuple[tuple[str, ...], ...]:
    """Decode all complete, canonical identity-suffix alternatives.

    Args:
        value:
            Expected-scope object or trusted policy entry.
        context:
            Human-readable validation context.
        allow_legacy (optional):
            Whether to accept the singular legacy field used by persisted leases.
            Defaults to False.

    Returns:
        Distinct non-empty identity-suffix alternatives.

    Raises:
        ReviewError:
            If the scope is missing, ambiguous, or malformed.
    """
    if not isinstance(value, dict):
        raise ReviewError(f"{context} is malformed")
    has_allowed = "allowed_identity_suffix_sets" in value
    has_legacy = "identity_suffixes" in value
    if has_allowed == has_legacy or (has_legacy and not allow_legacy):
        raise ReviewError(f"{context} identity alternatives are malformed")
    raw_sets = (
        value.get("allowed_identity_suffix_sets")
        if has_allowed
        else [value.get("identity_suffixes")]
    )
    if not isinstance(raw_sets, list) or not raw_sets:
        raise ReviewError(f"{context} identity alternatives are malformed")
    alternatives: list[tuple[str, ...]] = []
    for raw_set in raw_sets:
        if not isinstance(raw_set, list) or not raw_set:
            raise ReviewError(f"{context} identity alternatives are malformed")
        if any(not isinstance(item, str) or not item for item in raw_set):
            raise ReviewError(f"{context} identity suffix is malformed")
        if len(set(raw_set)) != len(raw_set):
            raise ReviewError(f"{context} identity alternatives contain duplicates")
        for suffix in raw_set:
            parsed = _json_value(value=suffix, context=f"{context} identity suffix")
            if (
                not isinstance(parsed, list)
                or len(parsed) != 3
                or not isinstance(parsed[0], str)
                or not (parsed[1] is None or isinstance(parsed[1], bool))
                or not (parsed[2] is None or isinstance(parsed[2], bool))
                or json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
                != suffix
            ):
                raise ReviewError(f"{context} identity suffix is not canonical")
        alternatives.append(tuple(raw_set))
    if len({frozenset(item) for item in alternatives}) != len(alternatives):
        raise ReviewError(f"{context} identity alternatives are duplicated")
    return tuple(alternatives)


def _match_actual_scope(
    manifest: JsonObject,
    expected_sets: tuple[tuple[str, ...], ...],
    actual_set: set[str],
    modern_mixed: bool,
) -> tuple[str, ...] | None:
    """Match observed identities against the applicable trusted work plan.

    Returns:
        The matching suffix set, or ``None`` when observed identities differ.

    Raises:
        ReviewError: If modern applicable identities are malformed or untrusted.
    """
    if not modern_mixed:
        return next(
            (
                alternative
                for alternative in expected_sets
                if set(alternative) == actual_set
            ),
            None,
        )
    applicable = _string_list(
        manifest.get("applicable_identity_suffixes"), "Applicable identity suffixes"
    )
    if (
        not applicable
        or len(set(applicable)) != len(applicable)
        or not any(set(applicable) == set(item) for item in expected_sets)
    ):
        raise ReviewError("Applicable identity suffixes are malformed or untrusted")
    return tuple(applicable) if set(applicable) == actual_set else None


def _string_list(value: object, context: str) -> list[str]:
    """Validate and return a list containing only strings.

    Args:
        value: Value to validate.
        context: Description used in the validation error.

    Returns:
        The input list, typed as a list of strings.

    Raises:
        ReviewError: If ``value`` is not a list of strings.
    """
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ReviewError(f"{context} must be a list of strings")
    return t.cast(list[str], value)


def _required_object(parent: JsonObject, key: str) -> JsonObject:
    """Return a required dictionary field.

    Args:
        parent: Object containing the field.
        key: Field name.

    Returns:
        The dictionary stored at ``key``.

    Raises:
        ReviewError: If the field is not a dictionary.
    """
    value = parent.get(key)
    if not isinstance(value, dict):
        raise ReviewError(f"{key} must be an object")
    return value


def _required_string(parent: JsonObject, key: str) -> str:
    """Return a required non-empty string field.

    Args:
        parent: Object containing the field.
        key: Field name.

    Returns:
        The non-empty string stored at ``key``.

    Raises:
        ReviewError: If the field is missing, empty, or not a string.
    """
    value = parent.get(key)
    if not isinstance(value, str) or not value:
        raise ReviewError(f"{key} must be a non-empty string")
    return value


def _validate_covered_records(
    manifest: JsonObject, scope: JsonObject, store: BucketStore
) -> None:
    """Independently verify current canonical evidence for every claimed omission.

    Args:
        manifest:
            Submission metadata identifying the leased model, revision, and version.
        scope:
            Validated coverage partition, or a legacy full scope.
        store:
            Exact-file bucket adapter used to fetch canonical result bytes.

    Raises:
        ReviewError:
            If claimed coverage is unavailable, malformed, or incompatible.
    """
    if "covered_identity_suffixes" not in scope:
        return
    covered = _string_list(scope["covered_identity_suffixes"], "Covered identities")
    if not covered:
        return
    model = _required_object(manifest, "model")
    model_id = _required_string(model, "id")
    revision = _required_string(model, "revision")
    leased_version = _required_string(manifest, "euroeval_version")
    for identity in _expected_identities(value=covered, model_id=model_id):
        path = identity_to_path(identity=identity).as_posix()
        content = store.read_optional(
            bucket=os.environ.get("HF_RESULTS_BUCKET", HF_RESULTS_BUCKET), path=path
        )
        if content is None:
            raise ReviewError(f"Covered canonical record is unavailable: {path}")
        record = load_object(
            content=content, context=f"Covered canonical record {path}"
        )
        if record.get("schema_version") not in {"0.2.1", "0.3.0"} or not is_eee_record(
            record=record
        ):
            raise ReviewError(f"Covered canonical record is not valid EEE: {path}")
        library = _required_object(record, "eval_library")
        _required_object(library, "additional_details")
        try:
            actual = identity_from_eee_record(record=record)
        except (TypeError, ValueError) as error:
            raise ReviewError(
                f"Covered canonical identity is invalid: {path}"
            ) from error
        canonical_model = _required_object(record, "model_info")
        version = _required_string(library, "version")
        if (
            actual != identity
            or not scope.get("mutable_main")
            and canonical_model.get("revision") != revision
            or library.get("name") != "euroeval"
        ):
            raise ReviewError(
                f"Covered canonical identity or revision mismatch: {path}"
            )
        try:
            compatible = Version(version=version) >= Version(version=leased_version)
        except InvalidVersion as error:
            raise ReviewError(
                f"Covered canonical EuroEval version is malformed: {path}"
            ) from error
        if not compatible and not scope.get("mutable_main"):
            raise ReviewError(
                f"Covered canonical EuroEval version is incompatible: {path}"
            )


def _validate_result_entry(
    entry: object,
    content: bytes,
    submission_id: str,
    model_id: str,
    revision: str,
    language: str,
    euroeval_version: str,
    model_type: str,
) -> ValidatedRecord:
    """Verify one staged result entry and construct its validated record.

    Args:
        entry: Manifest entry containing path, digest, identity, and warnings.
        content: Exact bytes fetched in the submission batch.
        submission_id: Submission owning the staged result.
        model_id: Expected model identifier.
        revision: Expected immutable model revision.
        language: Expected evaluation language.
        euroeval_version: Expected EuroEval version.
        model_type: Expected model category.

    Returns:
        Validated identity, paths, exact content, digest, scores, and warnings.

    Raises:
        ReviewError: If the entry, staged bytes, EEE record, or expected metadata
            is invalid or inconsistent.
    """
    if not isinstance(entry, dict):
        raise ReviewError("Manifest result entry must be an object")
    digest = _required_string(entry, "digest")
    path = _required_string(entry, "path")
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ReviewError(f"Invalid SHA256 digest in {path}")
    expected_prefix = f"volunteer/submissions/{submission_id}/results/"
    if path != f"{expected_prefix}{digest}.json":
        raise ReviewError(
            f"Staged result path is not canonical under {expected_prefix}"
        )
    if content_digest(content) != digest:
        raise ReviewError(f"Staged bytes do not match SHA256 for {path}")
    record = load_object(content=content, context=path)
    if record.get("schema_version") not in {"0.2.1", "0.3.0"}:
        raise ReviewError(f"Unsupported EEE schema version in {path}")
    if not is_eee_record(record=record):
        raise ReviewError(f"{path} is not an EEE-format record.")
    try:
        identity = identity_from_eee_record(record=record)
    except (TypeError, ValueError) as error:
        raise ReviewError(str(error)) from error
    listed_identity = _identity_from_manifest(entry.get("identity"))
    if identity != listed_identity or identity[0] != model_id:
        raise ReviewError(f"Canonical identity mismatch for {path}")
    _validate_record_contract(
        record=record,
        model_id=model_id,
        revision=revision,
        language=language,
        euroeval_version=euroeval_version,
        model_type=model_type,
        path=path,
    )
    scores, warnings = _scores(record=record, path=path)
    model_info = t.cast(JsonObject, record.get("model_info", {}))
    model_details = model_info.get("additional_details")
    metadata = model_details if isinstance(model_details, dict) else {}
    missing_metadata = [
        field
        for field in ("commercially_licensed", "open", "trained_from_scratch")
        if field not in metadata
    ]
    invalid_metadata = [
        field
        for field in ("commercially_licensed", "open", "trained_from_scratch")
        if field in metadata and not isinstance(metadata[field], bool)
    ]
    if missing_metadata:
        warnings.append(
            "Missing precious metadata field(s): " + ", ".join(missing_metadata)
        )
    if invalid_metadata:
        warnings.append(
            "Non-boolean precious metadata field(s): " + ", ".join(invalid_metadata)
        )
    listed_warnings = _string_list(entry.get("warnings", []), f"warnings in {path}")
    return ValidatedRecord(
        identity=identity,
        digest=digest,
        staged_path=path,
        canonical_path=identity_to_path(identity).as_posix(),
        content=content,
        scores=scores,
        warnings=tuple(sorted({*warnings, *listed_warnings})),
    )


def _identity_from_manifest(value: object) -> ResultIdentity:
    """Parse and validate a canonical result identity from a manifest value.

    Args:
        value: JSON-encoded or already-decoded four-field identity.

    Returns:
        Identity tuple of model ID, dataset, validation-split flag, and few-shot flag.

    Raises:
        ReviewError: If the value is not a valid four-field identity.
    """
    parsed = _json_value(value, "manifest result identity")
    if (
        not isinstance(parsed, list)
        or len(parsed) != 4
        or not all(isinstance(item, str) for item in parsed[:2])
    ):
        raise ReviewError("Manifest result identity is malformed")
    return (
        t.cast(str, parsed[0]),
        t.cast(str, parsed[1]),
        _nullable_bool(parsed[2], "validation split"),
        _nullable_bool(parsed[3], "few-shot value"),
    )


def _scores(
    record: JsonObject, path: str
) -> tuple[tuple[tuple[str, float], ...], list[str]]:
    """Extract metric scores and report scores outside declared bounds.

    Args:
        record: Validated EEE result object.
        path: Staged path, used to identify validation errors.

    Returns:
        Metric-name/float-score pairs and warnings for declared-bound violations.

    Raises:
        ReviewError: If results, score metadata, or source dataset are invalid,
            including NaN or infinite scores.
    """
    raw = record.get("evaluation_results")
    if not isinstance(raw, list) or not raw:
        raise ReviewError(f"No evaluation results in {path}")
    scores: list[tuple[str, float]] = []
    warnings: list[str] = []
    for result in raw:
        if not isinstance(result, dict):
            raise ReviewError(f"Invalid evaluation result in {path}")
        name = result.get(
            "evaluation_name", result.get("metric_name", result.get("name"))
        )
        details = result.get("score_details")
        metric = result.get("metric_config")
        if (
            not isinstance(name, str)
            or not isinstance(details, dict)
            or not isinstance(metric, dict)
        ):
            raise ReviewError(f"Invalid score schema in {path}")
        source = result.get("source_data")
        library = t.cast(JsonObject, record["eval_library"])
        record_details = library.get("additional_details")
        dataset = (
            record_details.get("dataset") if isinstance(record_details, dict) else None
        )
        source_dataset = (
            source.get("dataset_name", source.get("dataset", source.get("name")))
            if isinstance(source, dict)
            else None
        )
        if not isinstance(source, dict) or source_dataset != dataset:
            raise ReviewError(f"Score source dataset mismatch in {path}")
        if not isinstance(metric.get("lower_is_better"), bool):
            raise ReviewError(f"Invalid metric direction in {path}")
        score = details.get("score")
        if isinstance(score, bool) or not isinstance(score, int | float):
            raise ReviewError(f"Non-numeric score in {path}")
        numeric = float(score)
        if not math.isfinite(numeric):
            raise ReviewError(f"Non-finite score in {path}")
        scores.append((name, numeric))
        minimum = metric.get("min_score")
        maximum = metric.get("max_score")
        if (
            isinstance(minimum, int | float)
            and not isinstance(minimum, bool)
            and numeric < minimum
            or isinstance(maximum, int | float)
            and not isinstance(maximum, bool)
            and numeric > maximum
        ):
            warnings.append(
                f"{name}: score {numeric:g} is outside declared metric bounds"
            )
    return tuple(scores), warnings


def _validate_record_contract(
    record: JsonObject,
    model_id: str,
    revision: str,
    language: str,
    euroeval_version: str,
    model_type: str,
    path: str,
) -> None:
    """Check an EEE record against manifest model, language, version, and failure data.

    Language lists may be JSON-encoded or already decoded.

    Args:
        record: EEE record to validate.
        model_id: Expected model identifier.
        revision: Expected immutable model revision.
        language: Expected evaluation language.
        euroeval_version: Expected EuroEval version.
        model_type: Expected encoder or generative model category.
        path: Staged path included in validation errors.

    Raises:
        ReviewError: If model metadata, canary evidence, language, or instance status
            conflicts with the manifest contract.
    """
    model = _required_object(record, "model_info")
    aliases: list[str] = []
    for value in (model.get("id"), model.get("name"), model.get("aliases")):
        if isinstance(value, str):
            aliases.append(value)
        elif isinstance(value, list):
            aliases.extend(item for item in value if isinstance(item, str))
    if model_id not in aliases or model.get("revision") not in {None, revision}:
        raise ReviewError(f"Model identity or revision mismatch in {path}")
    library = _required_object(record, "eval_library")
    version = _required_string(library, "version")
    if library.get("name") != "euroeval" or _normalise_version(
        version
    ) != _normalise_version(euroeval_version):
        raise ReviewError(f"EuroEval version mismatch in {path}")
    details = _required_object(library, "additional_details")
    dataset = details.get("dataset")
    if isinstance(dataset, str) and (
        dataset == "contamination-canary" or dataset.startswith("contamination-canary-")
    ):
        evidence_value = _json_value(
            details.get("contamination_canary_evidence"),
            f"contamination_canary_evidence in {path}",
        )
        try:
            evidence = evidence_from_dict(evidence_value)
        except (TypeError, ValueError) as error:
            raise ReviewError(
                f"Invalid contamination-canary evidence in {path}"
            ) from error
        if (
            details.get("task") != "contamination-detection"
            or evidence.model_id != model_id
            or evidence.requested_revision != revision
            or evidence.resolved_revision != revision
            or evidence.identity_kind
            != ("mutable" if revision == "main" else "immutable")
            or (
                model_type == "encoder"
                and (
                    evidence.status != "not_applicable" or evidence.reason != "encoder"
                )
            )
            or (model_type == "generative" and evidence.reason == "encoder")
        ):
            raise ReviewError(f"Canary evidence identity mismatch in {path}")
    raw_results = _json_value(details.get("raw_results"), f"raw_results in {path}")
    if not isinstance(raw_results, list):
        raise ReviewError(f"raw_results is not a list in {path}")
    languages_value = details.get("languages")
    context = f"languages in {path}"
    languages = _string_list(_json_value(languages_value, context), context)
    record_language = details.get("language", record.get("language"))
    if language not in languages or record_language not in {None, language}:
        raise ReviewError(f"Language mismatch in {path}")


def _normalise_version(value: str) -> str:
    """Remove a trailing development-release suffix from a version string.

    Args:
        value: Version string to normalize.

    Returns:
        The version with a terminal ``.dev`` plus digits suffix removed, if present.
    """
    return _VERSION_SUFFIX_RE.sub("", value)


def _validate_reused_entries(
    entries: list[object],
    store: BucketStore,
    model_id: str,
    revision: str,
    language: str,
    euroeval_version: str,
    model_type: str,
) -> tuple[ValidatedRecord, ...]:
    """Load immutable checkpoint-backed results without attributing production.

    Returns:
        Independently validated checkpoint-backed records.

    Raises:
        ReviewError: If provenance, bytes, identity, or EEE evidence is invalid.
    """
    validated: list[ValidatedRecord] = []
    for value in entries:
        if not isinstance(value, dict):
            raise ReviewError("Reused result entry must be an object")
        digest = _required_string(value, "digest")
        source = _required_string(value, "source_submission")
        path = _required_string(value, "path")
        identity = _identity_from_manifest(value.get("identity"))
        if identity[0] != model_id or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ReviewError("Reused result identity or digest is invalid")
        checkpoint_path = (
            f"volunteer/checkpoints/{hashlib.sha256(model_id.encode()).hexdigest()}"
            f"/{source}/{digest}.json"
        )
        checkpoint = load_object(
            store.read(store.staging_bucket, checkpoint_path), context=checkpoint_path
        )
        for field in (
            "path",
            "digest",
            "identity",
            "source_submission",
            "issue_number",
            "verified_contributor",
            "euroeval_version",
        ):
            if checkpoint.get(field) != value.get(field):
                raise ReviewError("Reused result differs from its immutable checkpoint")
        if path != f"volunteer/submissions/{source}/results/{digest}.json":
            raise ReviewError("Reused result path differs from its producer")
        for decision_path in store.list_decisions(submission_id=source):
            decision_bytes = store.read(bucket=store.staging_bucket, path=decision_path)
            decision = load_object(content=decision_bytes, context=decision_path)
            if (
                decision_path != f"volunteer/decisions/{source}.json"
                and decision_path
                != f"volunteer/decisions/{source}/{content_digest(decision_bytes)}.json"
            ):
                raise ReviewError("Reused source decision integrity is invalid")
            if (
                decision.get("submission_id") != source
                or decision.get("outcome") == "rejected"
            ):
                raise ReviewError("Reused result source is rejected or untrusted")
        content = store.read(store.staging_bucket, path)
        if content_digest(content) != digest:
            raise ReviewError(f"Reused bytes do not match SHA256 for {path}")
        record = load_object(content=content, context=path)
        canonical_identity = identity_from_eee_record(record=record)
        if canonical_identity != identity:
            raise ReviewError("Reused result bytes differ from checkpoint identity")
        # Reuse the full reviewer checks while preserving the original staged path.
        synthetic = dict(value)
        synthetic["path"] = f"volunteer/submissions/{source}/results/{digest}.json"
        validated.append(
            _validate_result_entry(
                entry=synthetic,
                content=content,
                submission_id=source,
                model_id=model_id,
                revision=t.cast(
                    str, t.cast(dict, record["model_info"]).get("revision") or "main"
                ),
                language=language,
                euroeval_version=_required_string(
                    _required_object(record, "eval_library"), "version"
                ),
                model_type=model_type,
            )
        )
    return tuple(validated)


def _validate_scope_policy(
    manifest: JsonObject, expected_scope: JsonObject, scope_policy: JsonObject
) -> tuple[tuple[str, ...], ...]:
    """Verify manifest alternatives against the independently trusted policy.

    Args:
        manifest:
            Submission manifest containing model and language metadata.
        expected_scope:
            Broker-issued scope embedded in the manifest.
        scope_policy:
            Maintainer-trusted scope policy.

    Returns:
        The validated remaining identity-suffix alternatives.

    Raises:
        ReviewError:
            If the manifest does not identify exactly one trusted policy entry
            or its scope metadata differs from that entry.
    """
    policies = scope_policy.get("policies")
    if not isinstance(policies, list):
        raise ReviewError("Trusted scope policy is malformed")
    model_type = manifest.get("model_type")
    language = manifest.get("language")
    matching = [
        item
        for item in policies
        if isinstance(item, dict)
        and item.get("model_type") == model_type
        and item.get("language") == language
    ]
    if not matching:
        raise ReviewError("Manifest scope has no trusted policy entry")
    trusted = t.cast(JsonObject, matching[0])
    trusted_scope = {
        json.dumps(
            {
                "allowed_identity_suffix_sets": item.get(
                    "allowed_identity_suffix_sets"
                ),
                "identity_suffixes": item.get("identity_suffixes"),
                "task_groups": item.get("task_groups"),
                "language_group": item.get("language_group"),
            },
            sort_keys=True,
        )
        for item in matching
    }
    if len(trusted_scope) != 1:
        raise ReviewError("Manifest scope has ambiguous trusted policy entries")
    manifest_language_group = _required_string(manifest, "language_group")
    expected_language_group = _required_string(expected_scope, "language_group")
    trusted_language_group = _required_string(trusted, "language_group")
    if not (
        manifest_language_group == expected_language_group == trusted_language_group
    ):
        raise ReviewError("Manifest language_group differs from trusted policy")
    if isinstance(manifest.get("reused_results"), list):
        _validate_modern_full_scope(
            expected_scope=expected_scope, scope_policy=scope_policy
        )
    trusted_sets = _identity_suffix_sets(value=trusted, context="Trusted policy")
    expected_sets = _identity_suffix_sets(
        value=expected_scope, context="Manifest expected scope", allow_legacy=True
    )
    if (
        "original_identity_suffix_sets" in expected_scope
        or "covered_identity_suffixes" in expected_scope
    ):
        _validate_coverage_partition(scope=expected_scope, trusted_sets=trusted_sets)
    elif {frozenset(item) for item in expected_sets} != {
        frozenset(item) for item in trusted_sets
    }:
        raise ReviewError("Manifest scope differs from policy identity alternatives")
    if expected_scope.get("task_groups") != trusted.get("task_groups"):
        raise ReviewError("Manifest scope differs from policy field task_groups")
    if expected_scope.get("warnings", []) != trusted.get("warnings", []):
        raise ReviewError("Manifest scope differs from policy field warnings")
    if "identity_suffixes" in expected_scope and expected_scope.get(
        "count"
    ) != trusted.get("count"):
        raise ReviewError("Manifest scope differs from policy field count")
    return expected_sets


def _validate_coverage_partition(
    scope: JsonObject, trusted_sets: tuple[tuple[str, ...], ...]
) -> None:
    """Require an exact partition of independently trusted official alternatives.

    Args:
        scope:
            Manifest scope carrying original, covered, and remaining identities.
        trusted_sets:
            Complete alternatives from the maintainer-trusted policy.

    Raises:
        ReviewError:
            If coverage proof fields are malformed or omit official work.
    """
    original = _identity_suffix_sets(
        value={
            "allowed_identity_suffix_sets": scope.get("original_identity_suffix_sets")
        },
        context="Original coverage scope",
    )
    if {frozenset(item) for item in original} != {
        frozenset(item) for item in trusted_sets
    }:
        raise ReviewError("Original coverage scope differs from trusted policy")
    if "identity_suffixes" in scope:
        raise ReviewError("Coverage scope requires allowed identity alternatives")
    covered = _string_list(scope.get("covered_identity_suffixes"), "Covered identities")
    if covered:
        _identity_suffix_sets(
            value={"allowed_identity_suffix_sets": [covered]}, context="Covered scope"
        )
    covered_set = set(covered)
    official = {suffix for alternative in trusted_sets for suffix in alternative}
    if not covered_set <= official:
        raise ReviewError("Covered scope contains identities outside trusted policy")
    remaining = _identity_suffix_sets(value=scope, context="Remaining coverage scope")
    missing = {
        frozenset(set(alternative) - covered_set) for alternative in trusted_sets
    }
    if frozenset() in missing or {frozenset(item) for item in remaining} != missing:
        raise ReviewError("Coverage scope is not an exact covered/missing partition")


def _validate_modern_full_scope(
    expected_scope: JsonObject, scope_policy: JsonObject
) -> None:
    """Require modern manifests to retain the complete trusted alternatives.

    Raises:
        ReviewError: If full trusted alternatives are absent or narrowed.
    """
    trusted = scope_policy.get("policies")
    alternatives = expected_scope.get("allowed_identity_suffix_sets")
    if not isinstance(trusted, list) or not isinstance(alternatives, list):
        raise ReviewError("Modern manifest must expose complete expected scope")
    # Full policy matching is performed by _validate_scope_policy; modern manifests
    # must not use the historical covered/remaining narrowing representation.
    if (
        "original_identity_suffix_sets" in expected_scope
        or "covered_identity_suffixes" in expected_scope
    ):
        raise ReviewError("Modern manifest cannot narrow the expected scope")


def manifest_summary(manifest: JsonObject) -> tuple[str, int, str, str]:
    """Extract the submission summary fields from a manifest.

    Args:
        manifest: Manifest object to summarize.

    Returns:
        A tuple of submission ID, positive issue number, verified contributor,
        and language.

    Raises:
        ReviewError: If a required field is missing or malformed.
    """
    submission_id = _required_string(manifest, "submission_id")
    contributor = _required_string(manifest, "verified_contributor")
    language = _required_string(manifest, "language")
    issue = manifest.get("issue_number")
    if isinstance(issue, bool) or not isinstance(issue, int) or issue <= 0:
        raise ReviewError("Manifest issue_number must be a positive integer")
    return submission_id, issue, contributor, language


def raise_on_identity_collisions(identities: c.Iterable[ResultIdentity]) -> None:
    """Reject distinct identities that sanitise to one canonical path.

    Args:
            identities:
                Canonical identities whose serialized paths must be unique.

    Raises:
            ReviewError:
                If two identities map to the same canonical path.
    """
    seen: list[ResultIdentity] = []
    for identity in identities:
        for previous in seen:
            try:
                raise_on_collision(previous, identity)
            except ValueError as error:
                raise ReviewError(str(error)) from error
        seen.append(identity)
