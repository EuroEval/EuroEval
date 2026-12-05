"""Shared reconciliation of final result winners against canonical predecessors."""

from __future__ import annotations

import json
import typing as t
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from . import result_conflict_prompt
from .result_conflicts import (
    ConflictChoice,
    ConflictDecision,
    ConflictReason,
    resolve_result_conflict,
)
from .result_identity import (
    ResultIdentity,
    UnresolvedResultConflictError,
    identity_from_eee_record,
    identity_to_path,
    raise_on_collision,
)


def _validate_choice(
    *,
    decision: ConflictDecision,
    current: dict[str, t.Any],
    candidate: dict[str, t.Any],
    current_bytes: bytes,
    candidate_bytes: bytes,
    identity: ResultIdentity,
) -> None:
    """Check that an adapter provided an explicit choice for this exact pair.

    Args:
        decision: Adapter decision to validate.
        current: Stored-side record.
        candidate: Incoming-side record.
        current_bytes: Exact bytes of the current contender.
        candidate_bytes: Exact bytes of the incoming contender.
        identity: Shared result identity.

    Raises:
        UnresolvedResultConflictError: If the choice is missing or bound to other bytes.
    """
    if (
        decision.evidence is None
        or decision.reason.value != "explicit_choice"
        or decision.selected not in (ConflictChoice.STORED, ConflictChoice.INCOMING)
    ):
        raise UnresolvedResultConflictError(
            f"Conflict resolver did not provide an explicit choice for {identity}"
        )
    expected = resolve_result_conflict(
        current=current,
        candidate=candidate,
        current_bytes=current_bytes,
        candidate_bytes=candidate_bytes,
        choice=decision.selected,
    )
    if decision.evidence != expected.evidence:
        raise UnresolvedResultConflictError(
            f"Conflict resolver choice is not bound to the exact pair for {identity}"
        )


@dataclass(frozen=True)
class _Contender:
    """One local or incoming contender with the exact bytes used for comparison."""

    content: bytes
    record: dict[str, t.Any]
    path: Path | None = None


class _BatchChoices:
    """Inventory conflicts and validate the choices across one batch."""

    def __init__(self, *, resolver: Callable[..., ConflictDecision] | None) -> None:
        """Initialise a choice adapter and a terminal cache for this batch.

        Args:
            resolver: Terminal or custom owner-choice adapter, if configured.
        """
        self._resolver = resolver
        self._previews: dict[str, list[tuple[dict, dict]]] = {}
        self._model_choices: dict[str, ConflictChoice] = {}

    def inventory(
        self,
        *,
        groups: Mapping[ResultIdentity, list[_Contender]],
        incoming: Mapping[ResultIdentity, list[_Contender]] | None = None,
        predecessors: Mapping[ResultIdentity, _Contender] | None = None,
    ) -> None:
        """Build one preview per unresolved identity before any terminal choice.

        Args:
            groups: Initial contenders grouped by identity.
            incoming: Collection contenders that follow the stored aliases.
            predecessors: Processing predecessors compared only to input winners.
        """
        if self._resolver is not result_conflict_prompt.resolve_result_interactively:
            return
        incoming = incoming or {}
        predecessors = predecessors or {}
        for identity in dict.fromkeys((*groups, *incoming)):
            current, *rest = [*groups.get(identity, []), *incoming.get(identity, [])]
            # Until the first unresolved pair, the winner is deterministic.
            for candidate in rest:
                decision = _compare(current=current, candidate=candidate)
                if decision.needs_choice:
                    self._add_preview(current=current, candidate=candidate)
                    break
                current = _selected(
                    current=current, candidate=candidate, decision=decision
                )
            else:
                predecessor = predecessors.get(identity)
                if (
                    predecessor is not None
                    and _compare(current=predecessor, candidate=current).needs_choice
                ):
                    self._add_preview(current=predecessor, candidate=current)

    def _add_preview(self, *, current: _Contender, candidate: _Contender) -> None:
        """Store the first unresolved pair for this identity.

        Args:
            current: Current contender.
            candidate: Conflicting contender.
        """
        model_id = identity_from_eee_record(current.record)[0]
        self._previews.setdefault(model_id, []).append(
            (current.record, candidate.record)
        )

    def select(
        self, *, contenders: Sequence[_Contender]
    ) -> tuple[_Contender, list[ConflictDecision]]:
        """Fold ordered contenders using automatic policy and exact owner choices.

        Args:
            contenders: Nonempty sequence of contenders for one result identity.

        Returns:
            The winner and explicit adapter decisions made along the way.
        """
        current = contenders[0]
        explicit: list[ConflictDecision] = []
        explicitly_selected = False
        for candidate in contenders[1:]:
            decision = _compare(current=current, candidate=candidate)
            if decision.needs_choice:
                decision = self.resolve(
                    current=current.record,
                    candidate=candidate.record,
                    current_bytes=current.content,
                    candidate_bytes=candidate.content,
                )
                _validate_choice(
                    decision=decision,
                    current=current.record,
                    candidate=candidate.record,
                    current_bytes=current.content,
                    candidate_bytes=candidate.content,
                    identity=identity_from_eee_record(current.record),
                )
                explicit.append(decision)
            if (
                explicitly_selected
                and decision.reason is ConflictReason.IDENTICAL
                and decision.selected is ConflictChoice.STORED
            ):
                continue
            winner = _selected(current=current, candidate=candidate, decision=decision)
            if (
                winner is not current
                or decision.reason is ConflictReason.EXPLICIT_CHOICE
            ):
                explicitly_selected = decision.reason is ConflictReason.EXPLICIT_CHOICE
            current = winner
        return current, explicit

    def resolve(
        self,
        *,
        current: dict[str, t.Any],
        candidate: dict[str, t.Any],
        current_bytes: bytes,
        candidate_bytes: bytes,
    ) -> ConflictDecision:
        """Request a choice from the configured adapter for the exact given pair.

        Args:
            current: Stored-side record.
            candidate: Incoming-side record.
            current_bytes: Exact bytes of the current contender.
            candidate_bytes: Exact bytes of the incoming contender.

        Returns:
            The adapter's decision, to be validated by the comparison that needs it.

        Raises:
            UnresolvedResultConflictError: If there is no owner-choice adapter.
        """
        identity = identity_from_eee_record(current)
        if self._resolver is None:
            differences = (
                ", ".join(
                    sorted(
                        key
                        for key in current.keys() | candidate.keys()
                        if current.get(key) != candidate.get(key)
                    )
                )
                or "unknown differences"
            )
            raise UnresolvedResultConflictError(
                f"Unresolved result conflict for {identity}: {differences}"
            )
        if self._resolver is result_conflict_prompt.resolve_result_interactively:
            return result_conflict_prompt.resolve_result_interactively(
                current=current,
                candidate=candidate,
                current_bytes=current_bytes,
                candidate_bytes=candidate_bytes,
                model_choices=self._model_choices,
                model_conflicts=self._previews.get(identity[0]),
            )
        return self._resolver(
            current=current,
            candidate=candidate,
            current_bytes=current_bytes,
            candidate_bytes=candidate_bytes,
        )


def _compare(*, current: _Contender, candidate: _Contender) -> ConflictDecision:
    """Compare contenders with their original bytes for evidence.

    Args:
        current: Current contender.
        candidate: Incoming contender.

    Returns:
        The automatic decision for the pair.
    """
    return resolve_result_conflict(
        current=current.record,
        candidate=candidate.record,
        current_bytes=current.content,
        candidate_bytes=candidate.content,
    )


def _selected(
    *, current: _Contender, candidate: _Contender, decision: ConflictDecision
) -> _Contender:
    """Follow the policy winner, preferring a canonical file on an identical tie.

    Args:
        current: Current contender.
        candidate: Incoming contender.
        decision: Resolved comparison of those contenders.

    Returns:
        The selected contender.
    """
    if decision.selected is ConflictChoice.INCOMING or (
        decision.reason is ConflictReason.IDENTICAL
        and candidate.path == identity_to_path(decision.evidence.identity)
    ):
        return candidate
    return current


def _group_contenders(
    *, contenders: Sequence[_Contender]
) -> dict[ResultIdentity, list[_Contender]]:
    """Group contenders in their original order.

    Args:
        contenders: Records with valid result identities.

    Returns:
        Ordered contenders keyed by result identity.
    """
    groups: dict[ResultIdentity, list[_Contender]] = {}
    for contender in contenders:
        identity = identity_from_eee_record(contender.record)
        groups.setdefault(identity, []).append(contender)
    return groups


@dataclass(frozen=True)
class ReconciledResultBatch:
    """Final winners, publication payloads, and exact predecessor evidence."""

    records: dict[ResultIdentity, dict[str, t.Any]]
    payloads: dict[ResultIdentity, bytes]
    sources: dict[ResultIdentity, bytes]
    decisions: list[ConflictDecision]


def _result_batch(
    *,
    records: dict[ResultIdentity, dict[str, t.Any]],
    sources: Mapping[ResultIdentity, bytes],
    decisions: list[ConflictDecision],
    serialise: Callable[[dict[str, t.Any]], bytes],
) -> ReconciledResultBatch:
    """Produce final payloads with only their applicable predecessors.

    Args:
        records: Final record for each identity.
        sources: Captured source bytes.
        decisions: Final explicit incoming decisions.
        serialise: The publication format for the batch.

    Returns:
        Aligned record and evidence mappings.
    """
    return ReconciledResultBatch(
        records=records,
        payloads={identity: serialise(record) for identity, record in records.items()},
        sources={
            identity: sources[identity] for identity in records if identity in sources
        },
        decisions=decisions,
    )


def _validate_paths(*, identities: Iterable[ResultIdentity]) -> None:
    """Reject distinct result identities that map to the same canonical path.

    Args:
        identities: Identities in the batch.
    """
    by_path: dict[Path, ResultIdentity] = {}
    for identity in identities:
        path = identity_to_path(identity)
        raise_on_collision(by_path.setdefault(path, identity), identity)


def encode_collection_result(record: dict[str, t.Any]) -> bytes:
    """Encode a collected record in the compact staging and publication format.

    Args:
        record: A parsed result record, with its original key order.

    Returns:
        Compact ASCII-escaped JSON without a trailing newline.
    """
    return json.dumps(record, separators=(",", ":")).encode("utf-8")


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
        _validate_choice(
            decision=decision,
            current=stored,
            candidate=candidate,
            current_bytes=source,
            candidate_bytes=candidate_bytes,
            identity=identity,
        )

    if decision.selected is ConflictChoice.STORED:
        return stored, None
    return candidate, decision


@dataclass(frozen=True)
class StoredResult:
    """A parsed local result record and its exact bytes at a tree-relative path."""

    path: Path
    content: bytes
    record: dict[str, t.Any]


class CollectionResultBatch:
    """Resolve local aliases before merging eligible incoming result records.

    Inspect ``sources`` to verify review predecessors before calling ``reconcile``.
    The batch does not touch the filesystem or publish anything.
    """

    def __init__(
        self,
        *,
        stored: Sequence[StoredResult],
        incoming: Sequence[dict[str, t.Any]],
        conflict_resolver: Callable[..., ConflictDecision] | None = None,
    ) -> None:
        """Resolve the stored aliases using the full batch's conflict inventory.

        Args:
            stored: Local result records in tree traversal order.
            incoming: Eligible incoming records in staging order.
            conflict_resolver: Owner-choice adapter; None uses automatic policy only.
        """
        aliases = _group_contenders(
            contenders=[
                _Contender(content=item.content, record=item.record, path=item.path)
                for item in stored
            ]
        )
        self._incoming = _group_contenders(
            contenders=[
                _Contender(content=encode_collection_result(record), record=record)
                for record in incoming
            ]
        )
        _validate_paths(identities=(*aliases, *self._incoming))
        self._choices = _BatchChoices(resolver=conflict_resolver)
        self._choices.inventory(groups=aliases, incoming=self._incoming)
        self._stored: dict[ResultIdentity, _Contender] = {}
        self._explicit_aliases: set[ResultIdentity] = set()
        sources: dict[ResultIdentity, bytes] = {}
        for identity, contenders in aliases.items():
            canonical_path = identity_to_path(identity)
            winner, decisions = self._choices.select(contenders=contenders)
            self._stored[identity] = winner
            if decisions:
                self._explicit_aliases.add(identity)
            sources[identity] = next(
                (item.content for item in contenders if item.path == canonical_path),
                winner.content,
            )
        self.sources: Mapping[ResultIdentity, bytes] = MappingProxyType(sources)

    def reconcile(
        self, *, approved_records: Mapping[ResultIdentity, bytes] | None = None
    ) -> ReconciledResultBatch:
        """Merge staged contenders after the caller validates review predecessors.

        Args:
            approved_records: Exact incoming payloads approved for reviewed identities.

        Returns:
            Final winners and only the proofs applicable to their predecessors.
        """
        records: dict[ResultIdentity, dict[str, t.Any]] = {}
        decisions: list[ConflictDecision] = []
        for identity in dict.fromkeys((*self._stored, *self._incoming)):
            contenders = self._incoming.get(identity, [])
            approval = (approved_records or {}).get(identity)
            stored = self._stored.get(identity)
            if approval is not None:
                # Review supersedes unapproved alternatives; it does not depend on
                # which contender the automatic policy would have selected.
                winner = next(
                    (item for item in contenders if item.content == approval), stored
                )
                incoming_decisions: list[ConflictDecision] = []
                if winner is None:
                    continue
            else:
                if stored is not None:
                    contenders = [stored, *contenders]
                winner, incoming_decisions = self._choices.select(contenders=contenders)
            record = winner.record
            source = self.sources.get(identity)
            if source is not None and (
                identity in self._explicit_aliases or incoming_decisions
            ):
                # The owner's batch choice already selected this contender. Its
                # role may flip when compared with the canonical predecessor.
                record, decision = reconcile_final_winner(
                    candidate=record,
                    source=source,
                    identity=identity,
                    prior_decisions=[],
                    conflict_resolver=None,
                    serialise=encode_collection_result,
                    approved_candidate_bytes=encode_collection_result(record),
                )
                if decision is not None:
                    decisions.append(decision)
            records[identity] = record
        return _result_batch(
            records=records,
            sources=self.sources,
            decisions=decisions,
            serialise=encode_collection_result,
        )


def reconcile_processed_results(
    *,
    records: Sequence[dict[str, t.Any]],
    sources: Mapping[ResultIdentity, bytes],
    conflict_resolver: Callable[..., ConflictDecision] | None = None,
) -> ReconciledResultBatch:
    """Select processed contenders before comparing to exact canonical predecessors.

    Args:
        records: Valid processed result records in processing order.
        sources: Exact local canonical bytes, when preparing publication.
        conflict_resolver: Owner-choice adapter; None uses automatic policy only.

    Returns:
        The winners with sorted UTF-8 payloads and applicable publication proofs.

    Raises:
        ValueError: If a predecessor identity does not match its key.
    """
    contenders = _group_contenders(
        contenders=[
            _Contender(content=encode_processed_result(record), record=record)
            for record in records
        ]
    )
    _validate_paths(identities=contenders)
    predecessors: dict[ResultIdentity, _Contender] = {}
    for identity, content in sources.items():
        if identity in contenders:
            record = json.loads(content)
            source_identity = identity_from_eee_record(record)
            if identity != source_identity:
                raise_on_collision(identity, source_identity)
                raise ValueError(
                    "Canonical predecessor has a different identity: "
                    f"{source_identity} vs {identity}"
                )
            predecessors[identity] = _Contender(
                path=identity_to_path(identity), content=content, record=record
            )
    choices = _BatchChoices(resolver=conflict_resolver)
    choices.inventory(groups=contenders, predecessors=predecessors)
    winners: dict[ResultIdentity, dict[str, t.Any]] = {}
    decisions: list[ConflictDecision] = []
    selected = {
        identity: choices.select(contenders=group)
        for identity, group in contenders.items()
    }
    for identity, (winner, prior_decisions) in selected.items():
        record = winner.record
        if identity in predecessors:
            record, decision = reconcile_final_winner(
                candidate=record,
                source=predecessors[identity].content,
                identity=identity,
                prior_decisions=prior_decisions,
                conflict_resolver=choices.resolve,
                serialise=encode_processed_result,
            )
            if decision is not None:
                decisions.append(decision)
        winners[identity] = record
    return _result_batch(
        records=winners,
        sources=sources,
        decisions=decisions,
        serialise=encode_processed_result,
    )


def encode_processed_result(record: dict[str, t.Any]) -> bytes:
    """Encode a processed result in the sorted UTF-8 publication format.

    Args:
        record: The processed record.

    Returns:
        Compact JSON without a trailing newline.
    """
    return json.dumps(
        record, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
