# ADR 0013: Represent volunteer invalid benchmark outcomes explicitly

- Status: Accepted
- Date: 2026-12-14
- Extends: [ADR 0010](0010-volunteer-runtime-plans.md) and
  [ADR 0011](0011-canonical-covered-plan-progression.md)

## Context

Runtime plans can include evaluations that cannot produce a score. A worker needs a
separate representation for these cases without treating a failure report as benchmark
evidence.

## Options considered

- Omit invalid evaluations: leaves plan accounting incomplete.
- Treat failures as scores or reusable coverage: falsely promotes untrusted claims.
- Record explicit invalid outcomes: preserves accounting while keeping failure claims
  distinct from canonical scored evidence.

## Decision

Workers may report an explicit invalid outcome associated with one canonical runtime
identity and a bounded diagnostic reason. These outcomes are untrusted failure claims,
not scores or reusable evidence. Scored, reused and invalid identities must exactly
partition the immutable runtime plan. Empty optional outcomes remain compatible with
older workers. Malformed flags, duplicate identities and canary identities are rejected.

Canaries and all existing provenance, ownership, revision, plausibility and review
checks remain in force. Broker and review integration must land before worker rollout.
This decision authorises no production change or deployment.

## Consequences

The shared protocol provides validated outcome decoding and exact accounting. Downstream
broker and review code must reject invalid claims as evidence and preserve existing
canary safeguards. No worker rollout is safe until that integration and review is
complete.
