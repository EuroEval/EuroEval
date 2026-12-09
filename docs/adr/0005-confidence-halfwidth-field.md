# 0005: Explicit confidence-interval halfwidth result field

- Status: Accepted
- Date: 2026-12-09

## Context

The result field suffix `_se` implies standard error, but EuroEval has historically
stored an approximate symmetric 95% confidence-interval halfwidth there. ADR 0003
preserves that historical contract and its calculation; this decision clarifies the
field name for newly written results without changing the quantity.

## Decision

New evaluations write uncertainty as `test_<metric>_ci95_halfwidth`. Readers continue
to accept historical `_se` values unchanged: they are neither scaled nor recomputed nor
reinterpreted. When both forms exist, the explicit `_ci95_halfwidth` field takes
precedence, including when its value is NaN. EEE import writes the canonical field;
EEE export accepts it first and falls back to `_se` only when canonical data is absent.
Both suffixes are excluded from metric discovery, while the external EEE confidence
interval structure remains unchanged.

Historical JSON and JSONL result files are not migrated or rewritten. Aggregate score
calculations remain as defined in ADR 0003; European Values repeat-mean intervals
remain the separate case in ADR 0004.

## Consequences

Consumers should use `_ci95_halfwidth` for new results. Legacy `_se` remains readable
for compatibility, even though its historical contents are a halfwidth rather than a
standard error. There is no bulk migration and no ambiguity-based fallback when both
keys are present.
