# 0001: Bootstrap confidence interval contract

- Status: Accepted
- Date: 2026-12-08

## Context

Bootstrap iterations are already resampled evaluation statistics. Dividing their sample
standard deviation by the square root of the iteration count treats them as ordinary
independent observations and collapses the reported uncertainty as more bootstrap
replicates are collected. The package's historical `_se` fields and the EEE interchange
format already use a symmetric 95% halfwidth, while rank-score bootstrap intervals have
asymmetric percentile endpoints.

## Options considered

- Retain the standard-error-of-the-mean formula, which gives artificially smaller
  intervals as replicate count grows.
- Use the sample standard deviation of bootstrap statistics with a normal 1.96 multiplier,
  retaining the existing package and EEE field shape.
- Redesign stored result fields and EEE schema to distinguish every uncertainty type.

## Decision

For dataset scores, keep the observed point mean and calculate the approximate normal 95%
interval as mean ± 1.96 times the sample standard deviation of raw bootstrap scores
(`ddof=1`). Keep `_se` as a compatibility alias for that halfwidth; EEE continues to
exchange the existing symmetric halfwidth without silently reinterpreting historical
records. Leaderboard aggregation recomputes spread from valid raw replicates and keeps
the third tuple value as sample standard deviation. Rank-score bootstrap draws one
existing per-model dataset statistic per occurrence, retains shared task-stratified
dataset resampling and fixed observed normalizers, and reports empirical percentile
bounds without converting them to symmetric margins. The observed point score remains
the sorting value.

## Consequences

Intervals no longer contract merely because the same bootstrap distribution has more
replicates. Ten replicates still produce a noisy approximate interval, not guaranteed
95% coverage. Rank uncertainty draws across models are an approximation and do not
estimate fully paired within-dataset covariance. Newly generated rank medians and ties
may differ; historical result files and raw scores are not rewritten. Unsupported
non-bootstrap evaluations remain point-only when their status is known. European Values
repeats are ordinary observations of a fixed loaded dataset, so its leaderboard uses the
sample standard deviation divided by the square root of the repeat count, with Student-t
intervals and Welch-Satterthwaite degrees of freedom for language aggregation. These
conditional repeat-mean intervals do not represent dataset-sampling uncertainty. Bootstrap
uncertainty elsewhere retains the normal 1.96 multiplier.
