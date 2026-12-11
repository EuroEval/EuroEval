# ADR 0011: Recheck covered runtime plans during queue discovery

- Status: Accepted
- Date: 2026-12-11
- Extends: [ADR 0010](0010-volunteer-runtime-plans.md)

## Context

A worker releases a canonical-only runtime plan without producing a submission.
Selecting the first language again would repeatedly load the same covered work and
starve later languages. Canonical coverage and installed runtime selection can change.

## Options considered

- Mark the language completed in GitHub: durable, but conflates canonical coverage with
  reviewed volunteer evidence and cannot invalidate naturally.
- Rotate claims without checking coverage: avoids immediate repetition but continues
  loading known covered work.
- Remember the verified plan temporarily and recheck it at discovery: progresses the
  queue without creating submissions or introducing another dataset-selection policy.

## Decision

After plan registration freshly verifies full canonical-only coverage under the owned
issue mutex, retain that plan in Redis for at most 24 hours. Scope the hint to the exact
model, revision, language, benchmark version, worker version, image digest and model
capability family. Claims with matching provenance recheck every remembered identity
against current coverage before skipping that language. Missing canonical coverage or
staged provenance invalidates the hint; coverage outages fail closed. Claims do not
extend its lifetime, so even unchanged release labels eventually require a new runtime
plan. This hint never creates a submission, completion marker, result, or volunteer
credit. Normal release retains all existing ownership and cleanup checks.

Lease updates atomically preserve any frozen plan omitted from an older snapshot and
reject contradictory plans. Heartbeats also reload the live lease after acquiring the
issue mutex. This prevents renewal from undoing concurrent plan registration.

Historical scope language groups may use the manifest's exact ISO language code or its
supported group title. Review validates either representation without rewriting any
immutable evidence; another code in the same language group remains invalid.

## Consequences

Queue progression requires extra fresh coverage reads but no model loading. Runtime
provenance changes immediately bypass old hints; expiry bounds undetectable selection
changes within identical release labels. Completeness remains relative to the runtime
plan, not an independent allowlist. No production deployment is authorised.
