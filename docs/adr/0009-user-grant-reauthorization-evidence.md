# ADR 0009: Persist confirmed user-grant reauthorization evidence

- Status: Accepted
- Date: 2026-12-11

## Context

GitHub App installation permissions and a user's renewable OAuth authority are
independent. Installation configuration can be verified without requiring a
volunteer's repository membership, while an ordinary comment write is the
reliable evidence that the user's authority can perform its intended task.
Best-effort comment repair can swallow failures after a claim has committed,
so confirmed rejection must survive that request.

## Options considered

- Treat every GitHub failure as reauthorization: simple, but mislabels provider
  outages, rate limits, and maintainer configuration defects.
- Probe authority with a temporary comment or require broader repository
  privileges: creates user-visible side effects or excludes ordinary volunteers.
- Persist an encrypted rejection marker only for confirmed user-authority
  failures: preserves the distinction without exposing tokens or probing writes.

## Decision

Classify confirmed invalid user tokens and intended comment-write rejection as
reauthorization-required, while keeping installation misconfiguration and
ambiguous provider failures retryable. Persist the optional marker within the
existing encrypted grant and its credential, generation, and lock fences.
The existing device-authorization flow replaces a marked grant with fresh
unflagged authority. Record refresh intent before sending a rotating-token request.
A returned rotation can be recovered, but an unresolved refresh outcome must not
resend the predecessor token; it remains a service error requiring fresh authority.

## Consequences

A committed claim remains committed when repair detects rejected authority;
subsequent worker requests can request device reauthorization. Existing encrypted
grants without the optional marker remain readable. HTTP 429, rate-limit 403,
5xx, transport failures, generic 403, and validation 422 must not be interpreted
as proof that user authority needs replacement. A comment request is not used as
a permission probe.
