# ADR 0012: Check worker routes before combined-image publication

- Status: Accepted
- Date: 2026-12-12
- Extends: [ADR 0010](0010-volunteer-runtime-plans.md)

## Context

A worker using runtime plans reached production while Sparkie's broker still ran the
previous implementation. Its `/api/worker/plan` requests returned 404 despite a healthy
container. The deployment smoke inventory omitted that route, and its legacy literal
405 response check also rejected valid native responses.

## Options considered

- Rely on manual rollout order: preserves flexibility but repeats the missed-route risk.
- Automatically deploy the broker on worker changes: removes a manual step but violates
  the requirement for explicit production permission and risks active volunteer state.
- Check production routes before combined-image publication: catches this failure
  without changing production or coupling releases to exact version labels.

## Decision

Require the default harmless production route smoke to pass before the worker-image
workflow publishes a combined image. Architecture-specific builds may still publish
candidates; this check does not promote `latest` or change the advertised release.

Include runtime-plan and canary-corpus routes in the smoke. Accept both legacy and native
method-error responses, retaining status, error and protocol validation. Test the smoke
against the real native application and verify that a missing plan route fails it.

Run the same read-only check after broker-source changes on main and daily to expose
missing routes independently of worker builds. Deployment remains explicitly authorised
and uses the existing Compose wrapper with Redis and credentials preserved.

## Consequences

New worker routes require broker deployment before combined-image publication succeeds.
An unavailable broker also blocks that publication; rerun the workflow after recovery.
API-only drift produces a failing workflow rather than an automatic production change.

Route discovery is not semantic compatibility or runtime attestation. These probes cannot
prove authenticated evaluation behaviour, and manually pinned architecture candidates
bypass the combined-image publication gate. Coordinated rollout and explicit promotion
verification remain necessary.
