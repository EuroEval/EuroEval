# 0006: Symmetric rank-interval display

- Status: Accepted
- Date: 2026-12-09

## Context

The approved leaderboard preview used `point ± margin` instead of displaying two
percentile endpoints. Generation must reproduce that display without a separate CSV
conversion step.

## Decision

Keep the observed point score and the existing bootstrap percentile calculation.
Display the larger absolute distance from the point to either endpoint as the margin.
This encloses both endpoints but hides asymmetry; it is a conservative presentation,
not a new symmetric interval estimator. Sorting and paired significance tests retain
the original quantities.

This supersedes only the endpoint-display decision in
[ADR 0003](0003-bootstrap-confidence-intervals.md).

## Consequences

Public CSV generation matches the approved preview. Historical bracketed rank intervals
remain supported by readers. Bootstrap dataset intervals still use the 1.96 multiplier.
