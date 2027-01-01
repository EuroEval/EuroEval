"""Public outcome tests for final result reconciliation."""

import hashlib
import json
from functools import partial
from pathlib import Path

import pytest

from leaderboards.result_conflicts import (
    ConflictChoice,
    ConflictDecision,
    resolve_result_conflict,
)
from leaderboards.result_identity import (
    UnresolvedResultConflictError,
    identity_from_eee_record,
    identity_to_path,
)
from leaderboards.result_reconciliation import (
    CollectionResultBatch,
    StoredResult,
    reconcile_final_winner,
    reconcile_processed_results,
)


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


@pytest.mark.parametrize("collection", [False, True])
@pytest.mark.parametrize("abort", [False, True])
def test_batches_fail_closed_after_a_conflict(*, collection: bool, abort: bool) -> None:
    """A stale custom decision or cancellation cannot produce a reconciled batch.

    Args:
        collection: Exercise the collection rather than processing interface.
        abort: The adapter aborts rather than supplying stale evidence.
    """
    stored = make_record(score=0.2)
    middle = make_record(score=0.5)
    final = make_record(score=0.8)
    identity = identity_from_eee_record(stored)
    source = (json.dumps(stored, indent=2) + "\n").encode()

    def choose(
        *, current: dict, candidate: dict, current_bytes: bytes, candidate_bytes: bytes
    ) -> ConflictDecision:
        """Approve the middle contender; reject or misbind the final contender.

        Args:
            current: Current contender.
            candidate: Proposed winner.
            current_bytes: Exact bytes of the current contender.
            candidate_bytes: Exact bytes of the candidate.

        Returns:
            A choice, potentially bound to stale bytes.

        Raises:
            UnresolvedResultConflictError: If the owner aborts.
        """
        if candidate == final and abort:
            raise UnresolvedResultConflictError("owner aborted")
        return resolve_result_conflict(
            current=current,
            candidate=candidate,
            current_bytes=source if candidate == final else current_bytes,
            candidate_bytes=candidate_bytes,
            choice=ConflictChoice.INCOMING,
        )

    with pytest.raises(UnresolvedResultConflictError):
        if collection:
            batch = CollectionResultBatch(
                stored=[
                    StoredResult(
                        path=identity_to_path(identity), content=source, record=stored
                    )
                ],
                incoming=[middle, final],
                conflict_resolver=choose,
            )
            batch.reconcile()
        else:
            reconcile_processed_results(
                records=[stored, middle, final],
                sources={identity: source},
                conflict_resolver=choose,
            )


@pytest.mark.parametrize("collection", [False, True])
def test_batches_reject_sanitised_collisions(*, collection: bool) -> None:
    """Unknown split and shot flags do not hide distinct colliding identities.

    Args:
        collection: Exercise the collection rather than processing interface.
    """
    records: list[dict[str, object]] = [
        {
            "model_info": {"id": "org/model"},
            "eval_library": {"additional_details": {"dataset": dataset}},
        }
        for dataset in ("a/b", "a_b")
    ]
    first, second = records
    identity = identity_from_eee_record(first)
    with pytest.raises(ValueError, match="Identity collision"):
        if collection:
            CollectionResultBatch(
                stored=[
                    StoredResult(
                        path=identity_to_path(identity),
                        content=serialise_record(first),
                        record=first,
                    )
                ],
                incoming=[second],
            ).reconcile()
        else:
            reconcile_processed_results(records=[first, second], sources={})


@pytest.mark.parametrize("canonical_predecessor", [False, True])
def test_batches_without_resolver_fail_closed_without_mutating_inputs(
    *, canonical_predecessor: bool
) -> None:
    """Unresolved contender and predecessor conflicts do not produce batches.

    Args:
        canonical_predecessor: Whether the conflict is against a stored predecessor.
    """
    first = make_record(score=0.2)
    second = make_record(score=0.8)
    identity = identity_from_eee_record(first)
    source = serialise_record(first)
    records_before = json.dumps([first, second], sort_keys=True)

    with pytest.raises(UnresolvedResultConflictError):
        if canonical_predecessor:
            reconcile_processed_results(records=[second], sources={identity: source})
        else:
            reconcile_processed_results(records=[first, second], sources={})

    assert json.dumps([first, second], sort_keys=True) == records_before


@pytest.mark.parametrize("canonical_score", [0.2, 0.7])
def test_collection_batch_binds_selected_alias_to_canonical_bytes(
    *, canonical_score: float
) -> None:
    """An explicit alias beats both a conflicting and an equivalent canonical file.

    Args:
        canonical_score: The canonical record's score, which may match the alias.
    """
    alias = {**make_record(score=0.7), "name": "modèle"}
    canonical = make_record(score=canonical_score)
    third = make_record(score=0.9)
    identity = identity_from_eee_record(canonical)
    predecessor = (json.dumps(canonical, indent=2) + "\n").encode()
    collection = CollectionResultBatch(
        stored=[
            StoredResult(
                path=Path("legacy/a.json"),
                content=serialise_record(alias),
                record=alias,
            ),
            StoredResult(
                path=Path("legacy/b.json"),
                content=serialise_record(third),
                record=third,
            ),
            StoredResult(
                path=identity_to_path(identity), content=predecessor, record=canonical
            ),
        ],
        incoming=[],
        conflict_resolver=partial(
            resolve_result_conflict, choice=ConflictChoice.STORED
        ),
    )
    batch = collection.reconcile()

    payload = serialise_record(alias)
    assert batch.records == {identity: alias}
    assert batch.payloads == {identity: payload}
    assert batch.sources == {identity: predecessor}
    [decision] = batch.decisions
    assert decision.selected is ConflictChoice.INCOMING
    assert decision.evidence.current_sha256 == hashlib.sha256(predecessor).hexdigest()
    assert decision.evidence.candidate_sha256 == hashlib.sha256(payload).hexdigest()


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


@pytest.mark.parametrize("choose_final", [False, True])
def test_processed_batch_requires_a_fresh_choice_for_final_pair(
    *, choose_final: bool
) -> None:
    """Choosing the last input does not authorise replacing a different predecessor.

    Args:
        choose_final: Whether to also authorise the actual final overwrite.
    """
    stored = make_record(score=0.2)
    middle = make_record(score=0.5)
    final = {**make_record(score=0.8), "name": "modèle"}
    identity = identity_from_eee_record(stored)
    source = (json.dumps(stored, indent=2) + "\n").encode()

    def choose(
        *, current: dict, candidate: dict, current_bytes: bytes, candidate_bytes: bytes
    ) -> ConflictDecision:
        """Keep the exact on-disk predecessor unless the overwrite is authorised.

        Args:
            current: Current contender or canonical predecessor.
            candidate: Candidate winner.
            current_bytes: Exact bytes of the stored side.
            candidate_bytes: Exact candidate bytes.

        Returns:
            An explicit byte-bound decision for the pair.
        """
        choice = (
            ConflictChoice.STORED
            if current_bytes == source and not choose_final
            else ConflictChoice.INCOMING
        )
        return resolve_result_conflict(
            current=current,
            candidate=candidate,
            current_bytes=current_bytes,
            candidate_bytes=candidate_bytes,
            choice=choice,
        )

    batch = reconcile_processed_results(
        records=[stored, middle, final],
        sources={identity: source},
        conflict_resolver=choose,
    )

    winner = final if choose_final else stored
    payload = json.dumps(
        winner, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode()
    assert batch.records == {identity: winner}
    assert batch.payloads == {identity: payload}
    assert batch.sources == {identity: source}
    if choose_final:
        [decision] = batch.decisions
        assert decision.evidence.current_sha256 == hashlib.sha256(source).hexdigest()
        assert decision.evidence.candidate_sha256 == hashlib.sha256(payload).hexdigest()
    else:
        assert batch.decisions == []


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
