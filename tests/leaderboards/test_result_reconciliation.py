"""Public outcome tests for final result reconciliation."""

import hashlib
import json
from functools import partial

import pytest

from leaderboards.result_conflicts import ConflictChoice, resolve_result_conflict
from leaderboards.result_identity import (
    UnresolvedResultConflictError,
    identity_from_eee_record,
)
from leaderboards.result_reconciliation import reconcile_final_winner


@pytest.mark.parametrize("approved", [False, True])
def test_approved_alias_overrides_automatic_preference(*, approved: bool) -> None:
    """Selected alias intent survives comparison against a preferred predecessor.

    Args:
        approved: Whether the owner explicitly selected the final alias.
    """
    stored = make_record(score=0.4)
    candidate = make_record(score=0.4, engine="litellm")
    source = (json.dumps(stored, indent=2) + "\n").encode()
    winner, decision = reconcile_final_winner(
        candidate=candidate,
        source=source,
        identity=identity_from_eee_record(record=candidate),
        prior_decisions=[],
        conflict_resolver=None,
        serialise=serialise_record,
        approved_candidate_bytes=serialise_record(candidate) if approved else None,
    )
    assert winner == (candidate if approved else stored)
    if approved:
        assert decision is not None
        assert decision.selected is ConflictChoice.INCOMING
        assert decision.evidence.current_sha256 == hashlib.sha256(source).hexdigest()
        assert (
            decision.evidence.candidate_sha256
            == hashlib.sha256(serialise_record(candidate)).hexdigest()
        )
    else:
        assert decision is None


def make_record(*, score: float, engine: str = "vllm") -> dict[str, object]:
    """Build two comparable results with a stable storage identity.

    Args:
        score: Evaluation score.
        engine: Inference engine used for the evaluation.

    Returns:
        An EEE result record.
    """
    return {
        "model_info": {"id": "org/model", "inference_engine": {"name": engine}},
        "eval_library": {
            "additional_details": {
                "dataset": "task",
                "validation_split": False,
                "few_shot": False,
            }
        },
        "evaluation_results": [{"score": score}],
    }


def serialise_record(record: dict[str, object]) -> bytes:
    """Encode a candidate with the collection payload convention.

    Args:
        record: Result record to encode.

    Returns:
        Exact compact JSON payload bytes.
    """
    return json.dumps(record, separators=(",", ":")).encode()


@pytest.mark.parametrize("stale", [False, True])
def test_only_exact_pair_evidence_is_reused(*, stale: bool) -> None:
    """A different predecessor byte representation invalidates earlier evidence.

    Args:
        stale: Whether prior evidence refers to different source bytes.
    """
    stored = make_record(score=0.4)
    candidate = make_record(score=0.6)
    source = json.dumps(stored, indent=2).encode()
    prior = resolve_result_conflict(
        current=stored,
        candidate=candidate,
        current_bytes=json.dumps(stored).encode() if stale else source,
        candidate_bytes=serialise_record(candidate),
        choice=ConflictChoice.INCOMING,
    )
    reconcile = partial(
        reconcile_final_winner,
        candidate=candidate,
        source=source,
        identity=identity_from_eee_record(record=candidate),
        prior_decisions=[prior],
        conflict_resolver=None,
        serialise=serialise_record,
    )
    if stale:
        with pytest.raises(UnresolvedResultConflictError):
            reconcile()
    else:
        winner, decision = reconcile()
        assert winner == candidate
        assert decision == prior


@pytest.mark.parametrize("choice", [ConflictChoice.STORED, ConflictChoice.INCOMING])
def test_resolver_choice_selects_winner(*, choice: ConflictChoice) -> None:
    """Explicit choices select the record and only incoming publication evidence.

    Args:
        choice: Owner's selected source.
    """
    stored = make_record(score=0.4)
    candidate = make_record(score=0.6)
    winner, decision = reconcile_final_winner(
        candidate=candidate,
        source=json.dumps(stored).encode(),
        identity=identity_from_eee_record(record=candidate),
        prior_decisions=[],
        conflict_resolver=partial(resolve_result_conflict, choice=choice),
        serialise=serialise_record,
    )
    assert winner == (stored if choice is ConflictChoice.STORED else candidate)
    assert (decision is not None) == (choice is ConflictChoice.INCOMING)
