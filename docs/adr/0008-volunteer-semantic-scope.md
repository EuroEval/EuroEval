# ADR 0008: Select volunteer scope by semantic identity

- Status: Superseded
- Date: 2026-12-11
- Superseded by: [ADR 0009](0009-volunteer-runtime-plans.md)

## Context

Volunteer API, workers and review may run different EuroEval releases while sharing
maintainer-trusted scope definitions. Release labels and generated policy versions
are diagnostic provenance, not scope identity. Requiring those labels to match blocks
otherwise compatible leases and submissions.

## Options considered

- Keep version-indexed scopes: preserves strict release coupling but causes harmless
  release-only drift to reject volunteer work.
- Remove validation: avoids drift but also removes trusted scope checks.
- Select trusted scope by exact model type and language, validating its complete
  independently trusted identities and task groups: decouples release labels while
  retaining authorization and result-integrity checks.

## Decision

Use exact model type and language to select trusted scope. Multiple entries are
acceptable only when their scope definitions agree; distinct scopes are ambiguous and
rejected. Legacy version labels remain accepted as provenance, not as selection keys.

## Consequences

Generated policy scope is stable across release-only changes. API admission, finalisation
and review continue to enforce identity alternatives, task groups, ownership, revisions,
canaries and submitted bytes. Release metadata remains useful for diagnostics and
recommendations but does not gate compatible volunteer work.
