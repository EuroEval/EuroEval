# ADR 0014: Reuse canonical results by requested model identity

- Status: Accepted
- Date: 2026-12-17

## Context

Canonical coverage is used to avoid repeating results in runtime plans. Treating the
producer's EuroEval version as a reuse requirement needlessly invalidates equivalent
results, while treating every resolved model revision as part of identity prevents
reuse when the moving `main` branch advances. Historical canonical results may not
contain revision metadata. This policy concerns existing-result reuse, not validation
of provenance on new worker submissions.

## Options considered

- Require matching or newer EuroEval producer versions and exact resolved revisions:
  preserves strict provenance matching but blocks valid reuse across releases and main
  movement.
- Ignore every revision: maximises reuse but can mix results for requests that explicitly
  select a non-main model revision.
- Use the existing result model identity: non-main explicit revisions use `@revision`,
  while implicit/default and explicit `main` requests use the untagged model identity.
  Producer version is validated as provenance but does not gate reuse.

## Decision

Canonical result reuse is determined by the requested model identity and the ordinary
result identity. A specifically requested non-main revision remains distinct through the
existing `@revision` model identity convention. Implicit/default or explicit `main`
requests may reuse otherwise matching results regardless of the resolved current main
revision, and missing historical revision metadata does not disqualify a record. A valid
EuroEval producer version is required for record trust but its ordering does not affect
reuse. The public volunteer queue currently accepts untagged model IDs and selects
`main`; this decision does not add pinned-request syntax. This does not relax validation
of provenance for newly submitted worker results.

## Consequences

Coverage continues to validate canonical record structure and identity and fails closed
when coverage cannot be established. Main movement and EuroEval upgrades no longer
invalidate otherwise matching canonical coverage. Explicit non-main revision requests
remain isolated by model identity. Worker submission provenance, runtime-plan
completeness, signed markers, ownership, canaries and immutable-byte safeguards remain
unchanged.
