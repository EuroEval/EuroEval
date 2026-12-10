# 0004: European Values conditional repeat-mean intervals

- Status: Accepted
- Date: 2026-12-08

## Context

European Values evaluates repeated runs against a fixed loaded set of questions. These
repeats can estimate run-to-run variation conditional on those questions, but not
uncertainty from sampling a broader dataset. They are distinct from bootstrap statistics,
whose interval contract remains in [ADR 0003](0003-bootstrap-confidence-intervals.md).

## Decision

For European Values, calculate the repeat mean's standard error as sample standard
deviation divided by the square root of the number of valid repeats. Display a two-sided
95% Student-t interval with `R - 1` degrees of freedom. Invalid repeat scores are excluded
before calculating uncertainty; stored point estimates remain unchanged. A singleton or
zero-variance sample has no
estimated sampling uncertainty and is displayed point-only or with a zero halfwidth,
respectively.

For multilingual aggregation, language means receive equal weight, regardless of repeat
count. Propagate their independent standard errors and use Welch-Satterthwaite degrees of
freedom for the resulting interval. This relies on an approximation that language-level
errors are independent; the method does not model cross-language covariance. All intervals
are conditional on the fixed questions and repeated-run independence assumption.
