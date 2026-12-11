# ADR 0010: Use worker runtime plans for volunteer completeness

- Status: Accepted
- Date: 2026-12-11
- Supersedes: [ADR 0008](0008-volunteer-semantic-scope.md)

## Context

The generated volunteer dataset policy duplicates the benchmark runtime's dataset and
shot-mode selection. Maintaining that independent list creates operational drift across
worker images, broker deployments and review tools. Semantic selection in ADR 0008
removed release-label coupling but retained this separate source of scope definitions.

## Options considered

- Retain generated semantic scopes: independently constrains dataset completeness but
  requires generation, packaging and deployment/review alignment.
- Freeze worker runtime plans: removes the duplicate dataset list and follows the
  installed benchmark runtime, but cannot independently attest that the worker selected
  every dataset that another runtime would select.
- Accept arbitrary uploaded subsets: simpler, but loses a stable completeness contract.

## Decision

Use the worker's runtime-derived ordinary result identities as the lease's immutable
plan. New claims require `runtime_plan_v1`. Workers register their full plan before
ordinary evaluation; the broker validates its form, freezes it and returns reusable
canonical coverage. Later plan changes and out-of-plan results are rejected.

Finalisation and review require submitted ordinary records plus independently verified
canonical coverage to account for the frozen plan. Completeness is relative to that
runtime plan, not an independently maintained dataset list. Ownership, revision,
language, identity, canary, provenance and immutable-byte checks remain in force.
Release labels remain diagnostic provenance, not runtime attestation.

Remove the generated policy artifact, generator, deployment override and release chores.
The lightweight broker packages only the shared worker protocol/types and language
modules, not the benchmark runtime or its heavy dependencies.

## Consequences

Dataset selection has one implementation in the installed benchmark runtime. A worker
plan is not independent proof of exhaustive benchmark selection; review must retain
its provenance, plausibility and canary checks rather than claiming that guarantee.

Active legacy leases reporting a valid plan remain accepted. Legacy leases without a
plan require a worker update before result acceptance or finalisation. New claims from
workers without `runtime_plan_v1` receive `426 worker_update_required` when work would
otherwise be admitted.

The API, worker image and review tool require a coordinated rollout that accounts for
active leases. This decision authorises no production deployment; rollout and any
production changes require separate explicit approval.
