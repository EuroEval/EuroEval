"""Private worker credentials and restart-safe lease state."""

import dataclasses
import hashlib
import json
import logging
import os
import threading
import time
import typing as t
from pathlib import Path

from leaderboards.result_identity import identity_from_eee_record

from .types import (
    CanaryInstruction,
    EEERecord,
    InvalidBenchmarkOutcome,
    JsonObject,
    Lease,
    ModelEvidence,
    decode_expected_scope,
    invalid_benchmark_outcome_from_dict,
    parse_identity_suffixes,
)

logger = logging.getLogger(__name__)


def _lease_from_state(value: object) -> Lease:
    """Decode a persisted lease and normalise its expected-scope shape.

    Args:
        value:
            JSON-compatible persisted lease value.

    Returns:
        The validated lease.

    Raises:
        ValueError:
            If the lease or its trusted scope is malformed.
    """
    if not isinstance(value, dict):
        raise ValueError("lease is not an object")
    required = (
        "lease_id",
        "issue_number",
        "model_id",
        "model_revision",
        "language",
        "euroeval_version",
        "image_digest",
        "worker_version",
        "expires_at",
        "model_type",
        "model_metadata",
    )
    if any(key not in value for key in required):
        raise ValueError("lease is incomplete")
    model_type = value["model_type"]
    if model_type not in {"encoder", "generative"}:
        raise ValueError("model_type is malformed")
    selected_gpu_uuid = value.get("selected_gpu_uuid")
    if selected_gpu_uuid is not None and (
        not isinstance(selected_gpu_uuid, str) or not selected_gpu_uuid
    ):
        raise ValueError("selected_gpu_uuid is malformed")
    selected_gpu_index = value.get("selected_gpu_index")
    if selected_gpu_index is not None and (
        isinstance(selected_gpu_index, bool) or not isinstance(selected_gpu_index, int)
    ):
        raise ValueError("selected_gpu_index is malformed")
    gpu_memory_utilisation = value.get("gpu_memory_utilisation", 0.8)
    if (
        isinstance(gpu_memory_utilisation, bool)
        or not isinstance(gpu_memory_utilisation, (int, float))
        or not 0 < gpu_memory_utilisation <= 1
    ):
        raise ValueError("gpu_memory_utilisation is malformed")
    metadata = value["model_metadata"]
    if not isinstance(metadata, dict):
        raise ValueError("model_metadata is malformed")
    pipeline_tag = metadata.get("pipeline_tag")
    architectures = metadata.get("architectures")
    evidence_type = metadata.get("model_type")
    is_encoder_decoder = metadata.get("is_encoder_decoder")
    if (
        not isinstance(pipeline_tag, str)
        or not pipeline_tag.strip()
        or not isinstance(architectures, (list, tuple))
        or not architectures
        or not all(isinstance(item, str) and item for item in architectures)
        or evidence_type not in {"encoder", "generative"}
        or is_encoder_decoder is not None
        and not isinstance(is_encoder_decoder, bool)
    ):
        raise ValueError("model_metadata is malformed")
    if evidence_type != model_type:
        raise ValueError("model metadata contradicts model_type")
    expected_scope = (
        decode_expected_scope(value=value["expected_scope"])
        if value.get("expected_scope") is not None
        else None
    )
    return Lease(
        lease_id=value["lease_id"],
        issue_number=value["issue_number"],
        model_id=value["model_id"],
        model_revision=value["model_revision"],
        language=value["language"],
        euroeval_version=value["euroeval_version"],
        image_digest=value["image_digest"],
        worker_version=value["worker_version"],
        gpu_memory_utilisation=float(gpu_memory_utilisation),
        expires_at=value["expires_at"],
        model_type=model_type,
        selected_gpu_uuid=selected_gpu_uuid,
        selected_gpu_index=selected_gpu_index,
        model_metadata=ModelEvidence(
            pipeline_tag=pipeline_tag,
            architectures=tuple(architectures),
            model_type=evidence_type,
            is_encoder_decoder=is_encoder_decoder,
        ),
        expected_scope=expected_scope,
        contamination_canary=_canary_instruction(value.get("contamination_canary")),
    )


def _canary_instruction(value: object) -> CanaryInstruction | None:
    """Canary instruction.

    Args:
            value:
                Input value being decoded, validated, or serialised.

    Returns:
            Decoded canary instruction, or ``None`` when no instruction was persisted.

    Raises:
    ValueError:
            If the input does not have the required structure or value.
            The input is malformed or cannot be converted to the required value.
    """
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("contamination_canary is malformed")
    status = value.get("status")
    protocol = value.get("protocol_version")
    revision = value.get("corpus_revision")
    corpus_hash = value.get("corpus_sha256")
    reason = value.get("reason")
    if (
        status not in {"required", "not_applicable"}
        or not isinstance(protocol, str)
        or not isinstance(revision, str)
        or not isinstance(corpus_hash, str)
        or reason is not None
        and not isinstance(reason, str)
    ):
        raise ValueError("contamination_canary is malformed")
    return CanaryInstruction(
        status=t.cast(t.Literal["required", "not_applicable"], status),
        protocol_version=protocol,
        corpus_revision=revision,
        corpus_sha256=corpus_hash,
        reason=reason,
    )


@dataclasses.dataclass(frozen=True)
class PendingRecord:
    """A result and whether the broker has acknowledged it."""

    record_json: str
    digest: str
    acknowledged: bool = False

    @classmethod
    def from_record(cls, record: EEERecord) -> "PendingRecord":
        """Create pending state without re-serialising the result.

        Args:
                    record:
                        EEE result whose exact JSON and digest are copied.

        Returns:
                    The durable pending representation.
        """
        return cls(record_json=record.record_json, digest=record.digest)

    def to_record(self) -> EEERecord:
        """Return the exact result stored in this state entry.

        Returns:
            EEE record reconstructed from the exact stored JSON and digest.
        """
        return EEERecord(record_json=self.record_json, digest=self.digest)


@dataclasses.dataclass(frozen=True)
class ActiveLease:
    """A lease and all locally durable result acknowledgements."""

    lease: Lease
    records: tuple[PendingRecord, ...]
    github_login: str | None = None
    finalised_submission_id: str | None = None
    evaluation_failures: int = 0
    release_pending: bool = False
    release_reason: str | None = None
    managed_image_digest: str | None = None
    applicable_identity_suffixes: tuple[str, ...] = ()
    evaluation_complete: bool = False
    invalid_benchmarks: tuple[InvalidBenchmarkOutcome, ...] = ()


class StateStore:
    """Persist credentials and one isolated active lease atomically."""

    def __init__(self, directory: Path) -> None:
        """Initialise state beneath ``directory``.

        Args:
            directory:
                Directory.
        """
        self.directory = directory
        self.path = directory / "state.json"
        self.active_path = directory / "active-lease.json"
        self.submission_path = directory / "last-submission.json"
        self.archive_dir = directory / "archive"
        self._lock = threading.RLock()

    def add_invalid_benchmark(self, outcome: InvalidBenchmarkOutcome) -> None:
        """Durably checkpoint one invalid outcome in the frozen evaluation plan.

        Malformed, unplanned, duplicate and scored claims fail validation with
        ``ValueError`` before the durable checkpoint is changed.

        Args:
            outcome:
                Invalid outcome with a canonical identity and bounded reason.

        Raises:
            RuntimeError:
                If there is no active lease.
        """
        with self._lock:
            active = self.load_active()
            if active is None:
                raise RuntimeError(
                    "cannot add an invalid outcome without an active lease"
                )
            self._write_active_update(
                active, invalid_benchmarks=(*active.invalid_benchmarks, outcome)
            )

    def _write_active_update(self, active: ActiveLease, **changes: object) -> None:
        updated = dataclasses.replace(active, **changes)
        self._atomic_write(self.active_path, _active_dict(updated))

    def _atomic_write(self, path: Path, value: JsonObject) -> None:
        """Atomic write.

        Args:
            path:
                Path.
            value:
                Input value being decoded, validated, or serialised.
        """
        self.directory.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_text(
            json.dumps(
                value,
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n",
            encoding="utf-8",
        )
        os.chmod(temporary, 0o600)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        temporary.replace(path)
        os.chmod(path, 0o600)

    def load_active(self) -> ActiveLease | None:
        """Load the active lease, rejecting malformed or mixed state.

        Returns:
            The active lease, or ``None`` when no work is in progress.

        Raises:
            RuntimeError:
                If the active state is malformed.
            ValueError:
                If a stored record is not valid JSON.
        """
        if not self.active_path.exists():
            return None
        try:
            raw = json.loads(self.active_path.read_text(encoding="utf-8"))
            lease = _lease_from_state(raw["lease"])
            raw_records = raw["records"]
            if not isinstance(raw_records, list):
                raise ValueError("records is not a list")
            records = tuple(_pending_from_dict(item) for item in raw_records)
            github_login = raw.get("github_login")
            if github_login is not None and not isinstance(github_login, str):
                raise ValueError("github_login is malformed")
            evaluation_failures = raw.get("evaluation_failures", 0)
            if (
                not isinstance(evaluation_failures, int)
                or isinstance(evaluation_failures, bool)
                or evaluation_failures < 0
            ):
                raise ValueError("evaluation_failures is malformed")
            release_pending = raw.get("release_pending", False)
            if not isinstance(release_pending, bool):
                raise ValueError("release_pending is malformed")
            finalised_submission_id = raw.get("finalised_submission_id")
            if finalised_submission_id is not None and (
                not isinstance(finalised_submission_id, str)
                or not finalised_submission_id
            ):
                raise ValueError("finalised_submission_id is malformed")
            release_reason = raw.get("release_reason")
            if release_reason is not None and not isinstance(release_reason, str):
                raise ValueError("release_reason is malformed")
            suffixes = raw.get("applicable_identity_suffixes", [])
            evaluation_complete = raw.get("evaluation_complete", False)
            if not isinstance(suffixes, list) or not all(
                isinstance(item, str) for item in suffixes
            ):
                raise ValueError("applicable_identity_suffixes is malformed")
            if suffixes:
                parse_identity_suffixes(suffixes)
            if not isinstance(evaluation_complete, bool):
                raise ValueError("evaluation_complete is malformed")
            managed_image_digest = raw.get("managed_image_digest")
            if managed_image_digest is not None and (
                not isinstance(managed_image_digest, str) or not managed_image_digest
            ):
                raise ValueError("managed_image_digest is malformed")
            raw_invalid = raw.get("invalid_benchmarks", [])
            if not isinstance(raw_invalid, list):
                raise ValueError("invalid_benchmarks is not a list")
            invalid_benchmarks = tuple(
                invalid_benchmark_outcome_from_dict(value=item) for item in raw_invalid
            )
            active = ActiveLease(
                lease=lease,
                records=records,
                github_login=github_login,
                finalised_submission_id=finalised_submission_id,
                evaluation_failures=evaluation_failures,
                release_pending=release_pending,
                release_reason=release_reason,
                managed_image_digest=managed_image_digest,
                applicable_identity_suffixes=tuple(suffixes),
                evaluation_complete=evaluation_complete,
                invalid_benchmarks=invalid_benchmarks,
            )
            _validate_invalid_benchmarks(active=active)
            return active
        except (OSError, KeyError, TypeError, ValueError) as error:
            raise RuntimeError(
                f"invalid active worker state: {self.active_path}"
            ) from error

    def add_record(self, record: EEERecord) -> None:
        """Durably append one unique evaluation record.

        Raises:
            RuntimeError: If there is no active lease.
        """
        with self._lock:
            active = self.load_active()
            if active is None:
                raise RuntimeError("cannot add a record without an active lease")
            if any(item.digest == record.digest for item in active.records):
                return
            self._write_active_update(
                active, records=(*active.records, PendingRecord.from_record(record))
            )

    def archive_active(self) -> None:
        """Move expired or lost work aside before claiming another lease."""
        with self._lock:
            if not self.active_path.exists():
                return
            self.archive_dir.mkdir(parents=True, exist_ok=True)
            target = self.archive_dir / f"active-lease-{time.time_ns()}.json"
            self.active_path.replace(target)
            os.chmod(target, 0o600)

    def clear_active(self) -> None:
        """Remove the active lease after successful finalisation."""
        self.active_path.unlink(missing_ok=True)

    def clear_auth(self) -> None:
        """Forget an expired broker credential without touching lease state."""
        self.path.unlink(missing_ok=True)

    def load_auth(self) -> tuple[str, str] | None:
        """Return the saved opaque credential and verified login.

        Returns:
                    Saved credential and login, or ``None`` when absent.

        Raises:
                    RuntimeError:
                        If the state file is malformed.
        """
        if not self.path.exists():
            return None
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            credential = data["credential"]
            login = data["github_login"]
        except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
            raise RuntimeError(f"invalid worker state: {self.path}") from error
        if not isinstance(credential, str) or not isinstance(login, str):
            raise RuntimeError(f"invalid worker state: {self.path}")
        return credential, login

    def load_submission_id(self) -> str | None:
        """Return the most recently reported submission identifier.

        Returns:
                    Last submission identifier, or ``None`` when absent or invalid.

        Raises:
                    RuntimeError:
                        If the stored submission state is malformed.
        """
        if not self.submission_path.exists():
            return None
        try:
            value = json.loads(self.submission_path.read_text(encoding="utf-8"))[
                "submission_id"
            ]
        except (OSError, KeyError, TypeError, ValueError) as error:
            raise RuntimeError(
                f"invalid submission state: {self.submission_path}"
            ) from error
        return value if isinstance(value, str) and value else None

    def mark_evaluation_complete(self) -> None:
        """Mark evaluation complete while retaining records and acknowledgements.

        Raises:
            RuntimeError: If there is no active lease.
        """
        with self._lock:
            active = self.load_active()
            if active is None:
                raise RuntimeError("cannot complete a missing active lease")
            self._write_active_update(active, evaluation_complete=True)

    def mark_finalised(self, submission_id: str) -> None:
        """Persist ordinary finalisation for restart-safe acknowledgement.

        Args:
                    submission_id:
                        Identifier returned by the broker after submission.

        Raises:
                    RuntimeError:
                        If there is no active lease to finalise.
        """
        active = self.load_active()
        if active is None:
            raise RuntimeError("cannot finalise a missing active lease")
        self.save_active(
            lease=active.lease,
            records=active.records,
            github_login=active.github_login,
            finalised_submission_id=submission_id,
            evaluation_failures=active.evaluation_failures,
            release_pending=active.release_pending,
            release_reason=active.release_reason,
            managed_image_digest=active.managed_image_digest,
        )

    def save_active(
        self,
        lease: Lease,
        records: tuple[PendingRecord, ...] = (),
        github_login: str | None = None,
        finalised_submission_id: str | None = None,
        evaluation_failures: int = 0,
        release_pending: bool = False,
        release_reason: str | None = None,
        managed_image_digest: str | None = None,
        applicable_identity_suffixes: tuple[str, ...] | None = None,
        evaluation_complete: bool | None = None,
        invalid_benchmarks: tuple[InvalidBenchmarkOutcome, ...] | None = None,
    ) -> None:
        """Atomically save a lease before evaluation or submission starts.

        Args:
            lease:
                Lease whose state is being persisted.
            records (optional):
                Pending records retained for the active lease.
            github_login (optional):
                Verified account name associated with the broker credential.
            finalised_submission_id (optional):
                Finalised submission id.
            evaluation_failures (optional):
                Number of failed evaluator attempts retained across restarts.
            release_pending (optional):
                Whether an unfinished job must be released before claiming.
            release_reason (optional):
                Durable reason to send when retrying a pending release.
            managed_image_digest (optional):
                Managed container image digest associated with the lease.
            applicable_identity_suffixes:
                Planned result identities; omission preserves existing state.
            evaluation_complete:
                Whether evaluation is complete; omission preserves existing state.
            invalid_benchmarks:
                Invalid outcomes; omission preserves existing state for the same lease.

        Raises:
            RuntimeError:
                If an existing lease's managed provenance would change.
        """
        with self._lock:
            previous = self.load_active()
            if previous is not None and previous.lease.lease_id == lease.lease_id:
                if (
                    managed_image_digest is not None
                    and previous.managed_image_digest
                    not in (None, managed_image_digest)
                ):
                    raise RuntimeError("cannot change active managed image provenance")
                if managed_image_digest is None:
                    managed_image_digest = previous.managed_image_digest
                if applicable_identity_suffixes is None:
                    applicable_identity_suffixes = previous.applicable_identity_suffixes
                if invalid_benchmarks is None:
                    invalid_benchmarks = previous.invalid_benchmarks
                if evaluation_complete is None:
                    evaluation_complete = previous.evaluation_complete
            self._atomic_write(
                self.active_path,
                _active_dict(
                    ActiveLease(
                        lease=lease,
                        records=records,
                        github_login=github_login,
                        finalised_submission_id=finalised_submission_id,
                        evaluation_failures=evaluation_failures,
                        release_pending=release_pending,
                        release_reason=release_reason,
                        managed_image_digest=managed_image_digest,
                        applicable_identity_suffixes=applicable_identity_suffixes or (),
                        evaluation_complete=bool(evaluation_complete),
                        invalid_benchmarks=invalid_benchmarks or (),
                    )
                ),
            )

    def mark_release_pending(
        self, *, lease_id: str, github_login: str, reason: str = "worker_failed"
    ) -> bool:
        """Mark only the matching authenticated lease for terminal release.

        Args:
            lease_id:
                Lease identifier observed by the failing run.
            github_login:
                Authenticated owner of that lease.
            reason:
                Release reason to retain for restart-safe retries.

        Returns:
            Whether matching active state was marked.
        """
        with self._lock:
            active = self.load_active()
            if (
                active is None
                or active.lease.lease_id != lease_id
                or active.github_login != github_login
                or active.finalised_submission_id is not None
            ):
                return False
            self._atomic_write(
                self.active_path,
                _active_dict(
                    dataclasses.replace(
                        active, release_pending=True, release_reason=reason
                    )
                ),
            )
            return True

    def record_evaluation_failure(
        self, *, lease_id: str, max_failures: int
    ) -> ActiveLease:
        """Record an evaluation failure against the latest persisted lease.

        Args:
            lease_id:
                Identity of the lease whose evaluation failed.
            max_failures:
                Failure count after which release becomes mandatory.

        Returns:
            The updated active lease.

        Raises:
            RuntimeError:
                If the active lease is missing or has changed identity.
        """
        with self._lock:
            active = self.load_active()
            if active is None or active.lease.lease_id != lease_id:
                raise RuntimeError(
                    "cannot record failure for a missing or different lease"
                )
            updated = dataclasses.replace(
                active,
                evaluation_failures=active.evaluation_failures + 1,
                release_pending=(
                    active.release_pending
                    or active.evaluation_failures + 1 >= max_failures
                ),
            )
            self._atomic_write(self.active_path, _active_dict(updated))
            return updated

    def renew_active(self, lease: Lease) -> None:
        """Atomically persist a broker-issued lease renewal.

        Args:
                    lease:
                        Broker-issued lease to persist or renew.

        Raises:
                    RuntimeError:
                        If the active lease has disappeared or changed identity.
        """
        with self._lock:
            active = self.load_active()
            if active is None or active.lease.lease_id != lease.lease_id:
                raise RuntimeError("cannot renew a missing or different active lease")
            self._atomic_write(
                self.active_path, _active_dict(dataclasses.replace(active, lease=lease))
            )

    def save_auth(self, credential: str, github_login: str) -> None:
        """Save device-flow credentials with restrictive permissions.

        Args:
            credential:
                Opaque credential returned by broker device-flow authentication.
            github_login:
                Verified account name associated with the broker credential.
        """
        self._atomic_write(
            self.path, {"credential": credential, "github_login": github_login}
        )

    def save_canary_corpus(self, *, digest: str, content: str) -> Path:
        """Persist an exact lease-delivered corpus privately and idempotently.

        Args:
                    digest:
                        Expected SHA-256 digest of the corpus content.
                    content:
                        Exact lease-delivered corpus text to persist.

        Returns:
                    Path to the immutable local corpus.

        Raises:
                    ValueError:
                        If the content conflicts with its digest or an existing file.
        """
        if hashlib.sha256(content.encode()).hexdigest() != digest:
            raise ValueError("canary corpus digest does not match its bytes")
        directory = self.directory / "canary-corpus"
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(directory, 0o700)
        path = directory / f"{digest}.jsonl"
        if path.exists():
            if path.read_text(encoding="utf-8") != content:
                raise ValueError("canary corpus changed for an immutable digest")
            return path
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_text(content, encoding="utf-8")
        os.chmod(temporary, 0o600)
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        temporary.replace(path)
        os.chmod(path, 0o600)
        return path

    def save_plan(self, applicable_identity_suffixes: tuple[str, ...]) -> None:
        """Persist the evaluator's applicable result identity plan.

        Raises:
            RuntimeError: If there is no active lease.
        """
        applicable_identity_suffixes = parse_identity_suffixes(
            list(applicable_identity_suffixes)
        )
        with self._lock:
            active = self.load_active()
            if active is None:
                raise RuntimeError("cannot save a plan without an active lease")
            if (
                active.applicable_identity_suffixes
                and active.applicable_identity_suffixes != applicable_identity_suffixes
            ):
                raise RuntimeError("evaluation plan changed while resuming a lease")
            self._write_active_update(
                active, applicable_identity_suffixes=applicable_identity_suffixes
            )

    def save_records(self, records: tuple[PendingRecord, ...]) -> None:
        """Atomically replace result and acknowledgement state for the lease.

        Args:
                    records:
                        Pending result records to persist for the active lease.

        Raises:
                    RuntimeError:
                        If there is no active lease.
        """
        with self._lock:
            active = self.load_active()
            if active is None:
                raise RuntimeError("cannot save records without an active lease")
            self.save_active(
                lease=active.lease,
                records=records,
                github_login=active.github_login,
                finalised_submission_id=active.finalised_submission_id,
                evaluation_failures=active.evaluation_failures,
                release_pending=active.release_pending,
                release_reason=active.release_reason,
                managed_image_digest=active.managed_image_digest,
                applicable_identity_suffixes=active.applicable_identity_suffixes,
                evaluation_complete=active.evaluation_complete,
            )

    def save_submission_id(self, submission_id: str) -> None:
        """Persist a successful submission identifier for reporting.

        Args:
            submission_id:
                Submission id.
        """
        self._atomic_write(self.submission_path, {"submission_id": submission_id})


def _active_dict(active: ActiveLease) -> JsonObject:
    """Encode active state without touching result JSON text.

    Args:
            active:
                Active.

    Returns:
            The JSON-compatible active state.
    """
    _validate_invalid_benchmarks(active=active)
    value = dataclasses.asdict(active)
    value["records"] = list(value["records"])
    return value


def _validate_invalid_benchmarks(active: ActiveLease) -> None:
    """Reject invalid claims outside the plan or overlapping another outcome.

    Args:
        active:
            Complete lease state to validate before loading or checkpointing.

    Raises:
        ValueError:
            If an invalid claim is malformed, duplicated, unplanned, or scored.
    """
    if not active.invalid_benchmarks:
        return
    suffixes = []
    for outcome in active.invalid_benchmarks:
        validated = invalid_benchmark_outcome_from_dict(value=outcome.to_dict())
        suffixes.append(validated.identity_suffix)
    if len(set(suffixes)) != len(suffixes):
        raise ValueError("invalid benchmark outcomes contain duplicate identities")
    if not set(suffixes) <= set(active.applicable_identity_suffixes):
        raise ValueError("invalid benchmark outcome is not in the frozen plan")
    for pending in active.records:
        try:
            identity = identity_from_eee_record(record=pending.to_record().record)
        except (ValueError, TypeError, KeyError):
            continue
        suffix = json.dumps(identity[1:], ensure_ascii=False, separators=(",", ":"))
        if suffix in suffixes:
            raise ValueError("invalid benchmark outcome overlaps a scored record")


def _pending_from_dict(value: object) -> PendingRecord:
    """Pending from dict.

    Args:
            value:
                Input value being decoded, validated, or serialised.

    Returns:
            Validated pending record with its acknowledgement state.

    Raises:
    ValueError:
            If the input does not have the required structure or value.
            The input is malformed or cannot be converted to the required value.
    """
    if not isinstance(value, dict):
        raise ValueError("pending record is not an object")
    record_json = value.get("record_json")
    digest = value.get("digest")
    acknowledged = value.get("acknowledged", False)
    if (
        not isinstance(record_json, str)
        or not isinstance(digest, str)
        or not isinstance(acknowledged, bool)
    ):
        raise ValueError("pending record is malformed")
    EEERecord(record_json=record_json, digest=digest)
    expected = hashlib.sha256(record_json.encode("utf-8")).hexdigest()
    if digest != expected:
        raise ValueError("pending record digest does not match its JSON")
    return PendingRecord(record_json, digest, acknowledged)


def default_state_dir(*, readonly: bool = False) -> Path:
    """Select a writable container cache, then the user's cache directory.

    Args:
        readonly (optional):
            Select an existing location without probing or creating directories.

    Returns:
        A state directory.

    Raises:
        RuntimeError:
            If no candidate directory is writable.
    """
    configured = os.environ.get("EUROEVAL_WORKER_CACHE")
    candidates = [Path(configured)] if configured else []
    candidates.extend([Path("/cache"), Path.home() / ".cache" / "euroeval-worker"])
    if readonly and configured:
        return Path(configured)
    if readonly:
        return next((path for path in candidates if path.exists()), candidates[0])
    for candidate in candidates:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe = candidate / ".write-test"
            probe.touch()
            probe.unlink()
            return candidate
        except OSError:
            continue
    raise RuntimeError("no writable worker state directory; use --state-dir")
