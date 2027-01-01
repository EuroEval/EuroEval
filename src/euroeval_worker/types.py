"""Typed protocol objects shared by the worker and its broker."""

import dataclasses
import hashlib
import json
import typing as t

PROTOCOL_VERSION = "volunteer-worker/v1"


@dataclasses.dataclass(frozen=True)
class InvalidBenchmarkOutcome:
    """An explicit claim that one planned evaluation is not benchmarkable."""

    identity_suffix: str
    reason: str

    def to_dict(self) -> dict[str, str]:
        """Serialise this outcome for the worker protocol.

        Returns:
            The JSON-compatible outcome fields.
        """
        return {"identity_suffix": self.identity_suffix, "reason": self.reason}


def invalid_benchmark_outcome_from_dict(value: object) -> InvalidBenchmarkOutcome:
    """Decode and validate an explicit invalid benchmark outcome.

    Args:
        value: JSON-compatible outcome object.

    Returns:
        The validated outcome.

    Raises:
        ValueError: If the outcome is malformed or non-canonical.
    """
    if not isinstance(value, dict) or set(value) != {"identity_suffix", "reason"}:
        raise ValueError("invalid benchmark outcome has malformed fields")
    suffix = value["identity_suffix"]
    reason = value["reason"]
    parse_identity_suffixes([suffix])
    dataset = json.loads(suffix)[0]
    if dataset == "contamination-canary" or dataset.startswith("contamination-canary-"):
        raise ValueError("invalid benchmark outcome cannot replace a canary")
    if not isinstance(reason, str) or not reason.strip() or len(reason) > 512:
        raise ValueError("invalid benchmark outcome reason is invalid")
    return InvalidBenchmarkOutcome(identity_suffix=suffix, reason=reason)


def validate_plan_accounting(
    plan: t.Sequence[str],
    scored: t.Sequence[str],
    reused: t.Sequence[str],
    invalid: t.Sequence[str],
) -> None:
    """Require scored, reused and invalid identities to partition the runtime plan.

    Args:
        plan: Frozen ordinary runtime identities.
        scored: Identities with validated scores.
        reused: Identities with freshly verified reusable coverage.
        invalid: Identities with explicit terminal failure claims.

    Raises:
        ValueError: If the identities do not form an exact, duplicate-free partition.
    """
    planned = set(plan)
    groups = [list(scored), list(reused), list(invalid)]
    flattened = [item for group in groups for item in group]
    if len(planned) != len(plan) or len(set(flattened)) != len(flattened):
        raise ValueError("plan accounting contains duplicates")
    if set(flattened) != planned:
        raise ValueError("plan accounting does not exactly cover the runtime plan")


ModelType: t.TypeAlias = t.Literal["encoder", "generative"]


def parse_identity_suffixes(value: object) -> tuple[str, ...]:
    """Validate a canonical, duplicate-free list of result identity suffixes.

    Args:
        value: JSON-compatible sequence supplied by the worker protocol.

    Returns:
        Canonical identity suffixes in input order.

    Raises:
        ValueError: If any suffix is malformed, non-canonical, duplicated, or a canary.
    """
    if not isinstance(value, list) or not value:
        raise ValueError("identity suffixes must be a non-empty list")
    suffixes: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ValueError("identity suffix must be a string")
        try:
            parsed = json.loads(item)
        except (ValueError, TypeError) as error:
            raise ValueError("identity suffix is invalid JSON") from error
        if (
            not isinstance(parsed, list)
            or len(parsed) != 3
            or not isinstance(parsed[0], str)
            or parsed[0] == "contamination-detection"
            or (parsed[1] is not None and not isinstance(parsed[1], bool))
            or (parsed[2] is not None and not isinstance(parsed[2], bool))
            or json.dumps(parsed, ensure_ascii=False, separators=(",", ":")) != item
        ):
            raise ValueError("identity suffix is not canonical")
        suffixes.append(item)
    if len(set(suffixes)) != len(suffixes):
        raise ValueError("identity suffixes contain duplicates")
    return tuple(suffixes)


JsonValue: t.TypeAlias = (
    None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]
)
JsonObject: t.TypeAlias = dict[str, JsonValue]


@dataclasses.dataclass(frozen=True, init=False)
class EEERecord:
    """An exact EEE JSON object and its deterministic digest.

    ``record`` and ``sha256`` keyword arguments are accepted for compatibility
    with older evaluator adapters. New code should use ``record_json`` and
    ``digest`` so that the original bytes cannot be accidentally re-encoded.
    """

    record_json: str
    digest: str

    def __init__(
        self,
        record_json: str | JsonObject | None = None,
        digest: str | None = None,
        *,
        record: JsonObject | None = None,
        sha256: str | None = None,
    ) -> None:
        """Create a record, canonicalising dictionaries exactly once.

        Args:
                    record_json (optional):
                        Exact JSON text, or a JSON object to canonicalise.
                    digest (optional):
                        Expected SHA-256 digest of the corpus content.
                    record (optional):
                        EEE result whose exact JSON and digest are copied.
                    sha256 (optional):
                        Legacy alias for the expected record digest.

        Raises:
                    TypeError:
                        If neither a JSON string nor an object is supplied.
        """
        if record_json is None:
            record_json = record
        if isinstance(record_json, dict):
            record_json = canonical_json(record_json)
        if not isinstance(record_json, str):
            raise TypeError("record_json must be a JSON string or object")
        _validate_json_text(record_json)
        actual_digest = digest if digest is not None else sha256
        if actual_digest is None:
            actual_digest = hashlib.sha256(record_json.encode("utf-8")).hexdigest()
        object.__setattr__(self, "record_json", record_json)
        object.__setattr__(self, "digest", actual_digest)

    @property
    def sha256(self) -> str:
        """Expose the digest under the legacy attribute name.

        Returns:
            SHA-256 digest stored for this record.
        """
        return self.digest

    @property
    def identity_suffix(self) -> str:
        """Extract the compact dataset, split and shot identity from an EEE record.

        Returns:
            Canonical JSON identity suffix, normalising EEE string flags.

        Raises:
            ValueError: If model metadata, dataset metadata or flags are malformed.
        """
        record = self.record
        model_info = record.get("model_info")
        if not isinstance(model_info, dict):
            raise ValueError("EEE record model metadata is malformed")
        model_id = model_info.get("id") or model_info.get("name")
        if not isinstance(model_id, str) or not model_id:
            raise ValueError("EEE record model identifier is missing or malformed")
        library = record.get("eval_library")
        if not isinstance(library, dict):
            raise ValueError("EEE record evaluation metadata is malformed")
        details = library.get("additional_details")
        if not isinstance(details, dict):
            raise ValueError("EEE record additional details are malformed")
        dataset = details.get("dataset")
        if not isinstance(dataset, str) or not dataset:
            raise ValueError("EEE record dataset is missing or malformed")
        flags: list[bool | None] = []
        for key in ("validation_split", "few_shot"):
            value = details.get(key)
            if isinstance(value, str):
                normalised = {"true": True, "false": False, "none": None}
                if value.lower() not in normalised:
                    raise ValueError(f"EEE record {key} flag is malformed")
                value = normalised[value.lower()]
            if value is not None and not isinstance(value, bool):
                raise ValueError(f"EEE record {key} flag is malformed")
            flags.append(value)
        return json.dumps([dataset, *flags], ensure_ascii=False, separators=(",", ":"))

    @property
    def record(self) -> JsonObject:
        """Decode the record for compatibility with local evaluator callers.

        Returns:
                    Decoded EEE JSON object; ``ValueError`` if JSON is not an object.

        Raises:
                    ValueError:
                        If the stored JSON does not contain an object.
        """
        value = json.loads(self.record_json)
        if not isinstance(value, dict):
            raise ValueError("EEE record JSON must contain an object")
        return t.cast(JsonObject, value)


def _validate_json_text(value: str) -> None:
    """Validate json text.

    Args:
            value:
                Input value being decoded, validated, or serialised.

    Raises:
    ValueError:
            If the input does not have the required structure or value.
            The input is malformed or cannot be converted to the required value.
    """
    try:
        parsed = json.loads(value, parse_constant=_reject_constant)
    except (ValueError, json.JSONDecodeError) as error:
        raise ValueError(
            "record_json must be valid JSON without non-finite values"
        ) from error
    if not isinstance(parsed, dict):
        raise ValueError("record_json must contain a JSON object")


def canonical_json(value: JsonObject) -> str:
    """Serialise an EEE object deterministically and reject non-finite values.

    Args:
            value:
                Input value being decoded, validated, or serialised.

    Returns:
            The canonical JSON text.
    """
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    )


@dataclasses.dataclass(frozen=True)
class Gpu:
    """A single NVIDIA GPU discovered through nvidia-smi."""

    name: str
    uuid: str
    free_memory_bytes: int
    total_memory_bytes: int
    compute_capability: str | None
    index: int = 0


@dataclasses.dataclass(frozen=True)
class HardwareReport:
    """Hardware and software facts sent when claiming work."""

    architecture: str
    ram_bytes: int
    free_disk_bytes: int
    driver_version: str | None
    cuda_version: str | None
    pytorch_version: str | None
    gpus: tuple["Gpu", ...]
    gpu_memory_utilisation: float = 0.8
    selected_gpu_index: int | None = None
    selected_gpu_uuid: str | None = None


def _reject_constant(value: str) -> None:
    """Reject constant.

    Args:
            value:
                Input value being decoded, validated, or serialised.

    Raises:
    ValueError:
            If the input does not have the required structure or value.
            The input is malformed or cannot be converted to the required value.
    """
    raise ValueError(f"non-finite JSON constant {value!r} is not allowed")


@dataclasses.dataclass(frozen=True)
class AuthPoll:
    """Result of one device-flow poll."""

    pending: bool
    credential: str | None = None
    github_login: str | None = None
    retry_after: int | None = None


def auth_poll_from_dict(data: dict[str, object]) -> AuthPoll:
    """Decode an auth/poll response.

    Args:
            data:
                Broker response mapping to decode.

    Returns:
            The typed poll response.
    """
    _protocol(data)
    pending = data.get("status") == "pending" or bool(data.get("pending", False))
    return AuthPoll(
        pending=pending,
        credential=_optional_string(data, "credential"),
        github_login=_optional_string(data, "github_login"),
        retry_after=_optional_positive_integer(data, "retry_after"),
    )


def _optional_positive_integer(data: dict[str, object], key: str) -> int | None:
    """Optional positive integer.

    Args:
        data:
            Broker response object or persisted JSON fields.
        key:
            Tuple index or broker response field name, as applicable.

    Returns:
        Positive integer field value, clamped to at least one, or ``None`` when absent.
    """
    value = data.get(key)
    if value is None:
        return None
    parsed = _integer(data, key)
    return max(1, parsed)


def _integer(data: dict[str, object], key: str, default: int | None = None) -> int:
    """Integer.

    Args:
            data:
                Broker response mapping to decode.
            key:
                Field name to retrieve from the response object.
            default (optional):
                Fallback used when the response mapping omits the field.

    Returns:
            Integer converted from the named field or its default.

    Raises:
    ValueError:
            If the input does not have the required structure or value.
            The input is malformed or cannot be converted to the required value.
    """
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"broker response field {key!r} must be an integer")
    return int(value)


def _optional_string(data: dict[str, object], key: str) -> str | None:
    """Optional string.

    Args:
        data:
            Broker response object or persisted JSON fields.
        key:
            Tuple index or broker response field name, as applicable.

    Returns:
        String value for the named field, or ``None`` when absent or not a string.
    """
    value = data.get(key)
    return value if isinstance(value, str) else None


def _protocol(data: dict[str, object]) -> None:
    """Reject responses from a different broker protocol.

    Args:
            data:
                Broker response mapping to decode.

    Raises:
            ValueError:
                If the response protocol is unsupported.
    """
    if data.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("broker response has an unsupported protocol_version")


@dataclasses.dataclass(frozen=True)
class AuthStart:
    """Device-flow details returned by the broker."""

    session_id: str
    user_code: str
    verification_uri: str
    expires_in: int
    interval: int


def auth_start_from_dict(data: dict[str, object]) -> AuthStart:
    """Decode an auth/start response.

    Args:
            data:
                Broker response mapping to decode.

    Returns:
            The typed device-flow response.
    """
    _protocol(data)
    return AuthStart(
        session_id=_string(data, "session_id"),
        user_code=_string(data, "user_code"),
        verification_uri=_string(data, "verification_uri"),
        expires_in=_integer(data, "expires_in", 0),
        interval=_integer(data, "interval", 5),
    )


def _string(data: dict[str, object], key: str) -> str:
    """String.

    Args:
            data:
                Broker response mapping to decode.
            key:
                Field name to retrieve from the response object.

    Returns:
            Non-empty string from the named broker response field.

    Raises:
    ValueError:
            If the input does not have the required structure or value.
            The input is malformed or cannot be converted to the required value.
    """
    value = data.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"broker response field {key!r} must be a non-empty string")
    return value


@dataclasses.dataclass(frozen=True)
class ExpectedScope:
    """Exact benchmark alternatives and task groups authorised by the broker.

    Attributes:
        policy_version:
            Version of the trusted scope policy.
        language_group:
            Language-group identifier used by the broker.
        allowed_identity_suffix_sets:
            Complete, mutually exclusive result-identity alternatives.
        count:
            Expected result count for legacy single-alternative scopes, if present.
        warnings:
            Trusted warnings to include in the review manifest.
        task_groups:
            Task groups represented by the authorised identities.
    """

    policy_version: str
    language_group: str
    allowed_identity_suffix_sets: tuple[tuple[str, ...], ...]
    count: int | None
    warnings: tuple[str, ...]
    task_groups: tuple[str, ...]
    original_identity_suffix_sets: tuple[tuple[str, ...], ...] = ()
    covered_identity_suffixes: tuple[str, ...] = ()


def decode_expected_scope(value: object) -> ExpectedScope:
    """Decode legacy restart scope metadata without using it for admission.

    Legacy persisted scopes containing ``identity_suffixes`` are normalised to
    one allowed set. A scope containing both representations is rejected as
    ambiguous restart metadata.

    Args:
        value:
            JSON-compatible expected-scope value.

    Returns:
        The decoded scope.

    Raises:
        ValueError:
            If the broker response has malformed scope metadata.
    """
    if not isinstance(value, dict):
        raise ValueError("broker response expected_scope is required")
    policy_version = value.get("policy_version")
    language_group = value.get("language_group")
    has_allowed = "allowed_identity_suffix_sets" in value
    has_legacy = "identity_suffixes" in value
    if has_allowed == has_legacy:
        raise ValueError("broker response expected_scope identity sets are malformed")
    raw_sets = (
        value.get("allowed_identity_suffix_sets")
        if has_allowed
        else [value.get("identity_suffixes")]
    )
    allowed_sets = _identity_suffix_sets(value=raw_sets)
    raw_original_sets = value.get("original_identity_suffix_sets")
    if raw_original_sets is not None and not isinstance(
        raw_original_sets, (list, tuple)
    ):
        raise ValueError("broker response original identities are malformed")
    original_sets = (
        _identity_suffix_sets(value=raw_original_sets) if raw_original_sets else ()
    )
    covered = value.get("covered_identity_suffixes", [])
    if not isinstance(covered, (list, tuple)) or not all(
        isinstance(item, str) and item for item in covered
    ):
        raise ValueError("broker response covered identities are malformed")
    count = value.get("count")
    if count is not None and (
        isinstance(count, bool) or not isinstance(count, int) or count <= 0
    ):
        raise ValueError("broker response expected_scope count is malformed")
    if has_legacy and count != len(allowed_sets[0]):
        raise ValueError("broker response expected_scope count is inconsistent")
    warnings = value.get("warnings")
    task_groups = value.get("task_groups")
    if (
        not isinstance(policy_version, str)
        or not policy_version
        or not isinstance(language_group, str)
        or not language_group
        or not isinstance(warnings, (list, tuple))
        or not all(isinstance(item, str) for item in warnings)
        or not isinstance(task_groups, (list, tuple))
        or not task_groups
        or not all(isinstance(item, str) and item for item in task_groups)
    ):
        raise ValueError("broker response expected_scope is malformed")
    return ExpectedScope(
        policy_version=policy_version,
        language_group=language_group,
        allowed_identity_suffix_sets=allowed_sets,
        count=count,
        warnings=tuple(warnings),
        task_groups=tuple(task_groups),
        original_identity_suffix_sets=original_sets,
        covered_identity_suffixes=tuple(covered),
    )


def _identity_suffix_sets(value: object) -> tuple[tuple[str, ...], ...]:
    """Validate and canonicalise exact identity-suffix alternatives.

    Args:
        value:
            Candidate list of complete identity-suffix lists.

    Returns:
        Non-empty, duplicate-free identity-suffix alternatives.

    Raises:
        ValueError:
            If an alternative or suffix is malformed, non-canonical, or
            duplicated.
    """
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError("broker response expected_scope identity sets are malformed")
    alternatives: list[tuple[str, ...]] = []
    for raw_set in value:
        if not isinstance(raw_set, (list, tuple)) or not raw_set:
            raise ValueError(
                "broker response expected_scope identity sets are malformed"
            )
        suffixes = tuple(raw_set)
        if not all(isinstance(item, str) and item for item in suffixes):
            raise ValueError(
                "broker response expected_scope identity sets are malformed"
            )
        if len(set(suffixes)) != len(suffixes):
            raise ValueError(
                "broker response expected_scope identity set has duplicates"
            )
        for suffix in suffixes:
            parsed = json.loads(suffix)
            if (
                not isinstance(parsed, list)
                or len(parsed) != 3
                or not isinstance(parsed[0], str)
                or not (parsed[1] is None or isinstance(parsed[1], bool))
                or not (parsed[2] is None or isinstance(parsed[2], bool))
                or json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
                != suffix
            ):
                raise ValueError(
                    "broker response expected_scope identity suffix is malformed"
                )
        alternatives.append(suffixes)
    keys = {tuple(sorted(item)) for item in alternatives}
    if len(keys) != len(alternatives):
        raise ValueError("broker response expected_scope alternatives are duplicated")
    return tuple(alternatives)


@dataclasses.dataclass(frozen=True)
class CanaryInstruction:
    """Broker decision for one model-level contamination-canary collection."""

    status: t.Literal["required", "not_applicable"]
    protocol_version: str
    corpus_revision: str
    corpus_sha256: str
    reason: str | None = None


def _canary_instruction(value: object) -> CanaryInstruction | None:
    """Canary instruction.

    Args:
            value:
                Input value being decoded, validated, or serialised.

    Returns:
            Decoded canary instruction, or ``None`` when the field is absent.

    Raises:
    ValueError:
            If the input does not have the required structure or value.
            The input is malformed or cannot be converted to the required value.
    """
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("broker response contamination_canary is malformed")
    status = value.get("status")
    protocol = value.get("protocol_version")
    revision = value.get("corpus_revision")
    corpus_hash = value.get("corpus_sha256")
    reason = value.get("reason")
    if (
        status not in {"required", "not_applicable"}
        or not isinstance(protocol, str)
        or not protocol
        or not isinstance(revision, str)
        or not revision
        or not isinstance(corpus_hash, str)
        or len(corpus_hash) != 64
        or reason is not None
        and not isinstance(reason, str)
    ):
        raise ValueError("broker response contamination_canary is malformed")
    return CanaryInstruction(
        status=t.cast(t.Literal["required", "not_applicable"], status),
        protocol_version=protocol,
        corpus_revision=revision,
        corpus_sha256=corpus_hash,
        reason=reason,
    )


@dataclasses.dataclass(frozen=True)
class ModelEvidence:
    """Immutable Hub metadata copied into a broker-issued lease."""

    pipeline_tag: str
    architectures: tuple[str, ...]
    model_type: str
    is_encoder_decoder: bool | None = None


@dataclasses.dataclass(frozen=True)
class Lease:
    """One broker-issued evaluation lease.

    Attributes:
        lease_id:
            Unique broker-issued lease identifier.
        issue_number:
            GitHub issue containing the queued evaluation request.
        model_id:
            Hugging Face model repository identifier.
        model_revision:
            Immutable model revision to evaluate.
        language:
            Language code assigned to the lease.
        euroeval_version:
            EuroEval version required by the broker.
        image_digest:
            Digest of the authorised worker image.
        expires_at:
            ISO-formatted lease expiry time.
        model_type:
            Broad model type authorised by the broker.
        worker_version:
            Worker protocol implementation version.
        gpu_memory_utilisation:
            Maximum proportion of GPU memory available to the evaluator.
        selected_gpu_uuid:
            Stable identifier of the selected GPU, when available.
        selected_gpu_index:
            Process-visible index of the selected GPU, when available.
        model_metadata:
            Immutable model metadata verified by the broker.
        expected_scope:
            Legacy scope metadata retained only when loading old restart state.
    """

    lease_id: str
    issue_number: int
    model_id: str
    model_revision: str
    language: str
    euroeval_version: str
    image_digest: str
    expires_at: str
    model_type: str
    worker_version: str = "legacy-worker"
    gpu_memory_utilisation: float = 0.8
    selected_gpu_uuid: str | None = None
    selected_gpu_index: int | None = None
    model_metadata: ModelEvidence | None = None
    expected_scope: ExpectedScope | None = None
    contamination_canary: CanaryInstruction | None = None


@dataclasses.dataclass(frozen=True)
class Claim:
    """Broker claim response."""

    lease: Lease | None


def lease_from_dict(data: dict[str, object]) -> Lease:
    """Decode a lease response.

    Args:
        data:
            JSON-compatible broker lease response.

    Returns:
        The typed lease.

    Raises:
        ValueError:
            If the broker response is malformed or has an invalid fit value.
    """
    _protocol(data)
    selected_gpu_uuid = data.get("selected_gpu_uuid")
    if selected_gpu_uuid is not None and (
        not isinstance(selected_gpu_uuid, str) or not selected_gpu_uuid
    ):
        raise ValueError("broker response field 'selected_gpu_uuid' must be a string")
    gpu_memory_utilisation = _number(data, "gpu_memory_utilisation", 0.8)
    if not 0 < gpu_memory_utilisation <= 1:
        raise ValueError(
            "broker response gpu_memory_utilisation must be between 0 and 1"
        )
    model_type = _string(data, "model_type")
    if model_type not in {"encoder", "generative"}:
        raise ValueError("broker response model_type is unsupported")
    model_metadata = _model_evidence(data.get("model_metadata"))
    if model_metadata.model_type != model_type:
        raise ValueError("broker response model metadata contradicts model_type")
    contamination_canary = _canary_instruction(data.get("contamination_canary"))
    return Lease(
        lease_id=_string(data, "lease_id"),
        issue_number=_integer(data, "issue_number"),
        model_id=_string(data, "model_id"),
        model_revision=_string(data, "model_revision"),
        language=_string(data, "language"),
        euroeval_version=_string(data, "euroeval_version"),
        image_digest=_string(data, "image_digest"),
        worker_version=_string(data, "worker_version"),
        gpu_memory_utilisation=gpu_memory_utilisation,
        expires_at=_string(data, "expires_at"),
        model_type=model_type,
        selected_gpu_uuid=selected_gpu_uuid,
        selected_gpu_index=_optional_integer(data, "selected_gpu_index"),
        model_metadata=model_metadata,
        contamination_canary=contamination_canary,
    )


def _model_evidence(value: object) -> ModelEvidence:
    """Decode the broker's immutable model metadata evidence.

    Args:
            value:
                Input value being decoded, validated, or serialised.

    Returns:
            The decoded immutable model evidence.

    Raises:
            ValueError:
                If the evidence is missing or malformed.
    """
    if not isinstance(value, dict):
        raise ValueError("broker response model_metadata is required")
    pipeline_tag = value.get("pipeline_tag")
    architectures = value.get("architectures")
    evidence_type = value.get("model_type")
    is_encoder_decoder = value.get("is_encoder_decoder")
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
        raise ValueError("broker response model_metadata is malformed")
    return ModelEvidence(
        pipeline_tag=pipeline_tag,
        architectures=tuple(architectures),
        model_type=evidence_type,
        is_encoder_decoder=is_encoder_decoder,
    )


def _number(data: dict[str, object], key: str, default: float | None = None) -> float:
    """Number.

    Args:
            data:
                Broker response mapping to decode.
            key:
                Field name to retrieve from the response object.
            default (optional):
                Fallback used when the response mapping omits the field.

    Returns:
            Never returns; raises ``ValueError`` for a non-finite JSON constant.

    Raises:
    ValueError:
            If the input does not have the required structure or value.
            The input is malformed or cannot be converted to the required value.
    """
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"broker response field {key!r} must be a number")
    return float(value)


def _optional_integer(data: dict[str, object], key: str) -> int | None:
    """Optional integer.

    Args:
            data:
                Broker response mapping to decode.
            key:
                Field name to retrieve from the response object.

    Returns:
            Value derived from the documented inputs.

    Raises:
    ValueError:
            If the input does not have the required structure or value.
            The input is malformed or cannot be converted to the required value.
    """
    value = data.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"broker response field {key!r} must be an integer")
    return int(value)
