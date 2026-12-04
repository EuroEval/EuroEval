"""Shared reconciliation of final result winners against canonical predecessors."""

from __future__ import annotations

import json
import typing as t
from collections.abc import Callable

from .result_conflicts import ConflictChoice, ConflictDecision, resolve_result_conflict
from .result_identity import ResultIdentity, UnresolvedResultConflictError


def reconcile_final_winner(
    *,
    candidate: dict[str, t.Any],
    source: bytes,
    identity: ResultIdentity,
    prior_decisions: list[ConflictDecision],
    conflict_resolver: Callable[..., ConflictDecision] | None,
    serialise: Callable[[dict[str, t.Any]], bytes],
    approved_candidate_bytes: bytes | None = None,
) -> tuple[dict[str, t.Any], ConflictDecision | None]:
    """Reconcile a final input winner with its exact canonical predecessor.

    Explicit incoming choices are reused only when their evidence is bound to the
    same predecessor/winner pair. The source bytes are never re-serialised.

    Args:
        candidate: Final winner selected from incoming contenders.
        source: Exact bytes captured from the canonical predecessor.
        identity: Logical identity of both records.
        prior_decisions: Earlier contender choices for this identity.
        conflict_resolver: Optional terminal adapter for unresolved conflicts.
        serialise: Caller-specific candidate serializer.
        approved_candidate_bytes: Exact final payload explicitly approved by the
            caller; authorises this candidate over automatic stored preference.

    Returns:
        The selected record and any explicit incoming decision authorising it.

    Raises:
        UnresolvedResultConflictError: If policy requires a choice but none is
            available, or if the resolver returns evidence for a different pair.
    """
    stored = json.loads(source)
    candidate_bytes = serialise(candidate)
    if approved_candidate_bytes == candidate_bytes and candidate != stored:
        decision = resolve_result_conflict(
            current=stored,
            candidate=candidate,
            current_bytes=source,
            candidate_bytes=candidate_bytes,
            choice=ConflictChoice.INCOMING,
        )
        return candidate, decision

    decision = resolve_result_conflict(
        current=stored,
        candidate=candidate,
        current_bytes=source,
        candidate_bytes=candidate_bytes,
    )
    if not decision.needs_choice:
        if decision.selected is ConflictChoice.STORED:
            return stored, None
        return candidate, None

    expected = resolve_result_conflict(
        current=stored,
        candidate=candidate,
        current_bytes=source,
        candidate_bytes=candidate_bytes,
        choice=ConflictChoice.INCOMING,
    )
    for prior in reversed(prior_decisions):
        if (
            prior.reason.value == "explicit_choice"
            and prior.selected is ConflictChoice.INCOMING
            and prior.evidence == expected.evidence
        ):
            decision = prior
            break
    else:
        if conflict_resolver is None:
            differences = (
                ", ".join(
                    sorted(
                        key
                        for key in stored.keys() | candidate.keys()
                        if stored.get(key) != candidate.get(key)
                    )
                )
                or "unknown differences"
            )
            raise UnresolvedResultConflictError(
                f"Unresolved result conflict for {identity}: {differences}"
            )
        decision = conflict_resolver(
            current=stored,
            candidate=candidate,
            current_bytes=source,
            candidate_bytes=candidate_bytes,
        )
        if (
            decision.evidence is None
            or decision.reason.value != "explicit_choice"
            or decision.selected not in (ConflictChoice.STORED, ConflictChoice.INCOMING)
        ):
            raise UnresolvedResultConflictError(
                f"Conflict resolver did not provide an explicit choice for {identity}"
            )
        expected = resolve_result_conflict(
            current=stored,
            candidate=candidate,
            current_bytes=source,
            candidate_bytes=candidate_bytes,
            choice=decision.selected,
        )
        if decision.evidence != expected.evidence:
            raise UnresolvedResultConflictError(
                "Conflict resolver choice is not bound to the exact pair "
                f"for {identity}"
            )

    if decision.selected is ConflictChoice.STORED:
        return stored, None
    return candidate, decision
