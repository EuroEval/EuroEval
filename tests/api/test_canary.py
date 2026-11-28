"""Public contamination-canary evidence and corpus contracts."""

import pytest
from fastapi import HTTPException

from euroeval_api import canary

MODEL = "org/model"
REVISION = "a" * 40


def test_canary_evidence_rejects_forged_or_wrong_revision() -> None:
    """Accept encoder evidence while rejecting invalid protocol claims."""
    canary.validate_canary_evidence(evidence(), MODEL, REVISION)
    for invalid in (
        {**evidence(), "status": "collected", "reason": None},
        {**evidence(), "resolved_revision": "b" * 40},
        {**evidence(), "corpus_sha256": "0" * 64},
        {
            **evidence(),
            "status": "collected",
            "reason": None,
            "observations": [
                {
                    "row_id": "row",
                    "prompt_sha256": "0" * 64,
                    "normalised_completion": "",
                }
            ],
        },
    ):
        with pytest.raises(HTTPException):
            canary.validate_canary_evidence(invalid, MODEL, REVISION)


def evidence(
    *, status: str = "not_applicable", reason: str | None = "encoder"
) -> dict[str, object]:
    """Build evidence bound to the frozen protocol and model revision.

    Returns:
        Evidence payload suitable for public validation.
    """
    return {
        "schema_version": canary.CANARY_EVIDENCE_SCHEMA,
        "protocol_version": canary.CANARY_PROTOCOL_VERSION,
        "normaliser_version": canary.CANARY_NORMALISER_VERSION,
        "generation_version": canary.CANARY_GENERATION_VERSION,
        "model_id": MODEL,
        "requested_revision": REVISION,
        "resolved_revision": REVISION,
        "identity_kind": "immutable",
        "corpus_id": canary.CANARY_CORPUS_ID,
        "corpus_revision": canary.CANARY_CORPUS_REVISION,
        "corpus_sha256": canary.CANARY_CORPUS_SHA256,
        "row_count": 256,
        "status": status,
        "reason": reason,
        "backend": "test-backend",
        "observations": [],
    }
