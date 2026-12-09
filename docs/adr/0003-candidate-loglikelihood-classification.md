# ADR 0003: Candidate log-likelihood classification

## Status

Accepted

## Decision

Candidate log-likelihood classification is an opt-in research scoring mode for base
decoders on sequence and multiple-choice classification. It scores each complete
candidate continuation with the raw sum of its natural-log token probabilities and
selects the highest score. Candidate order breaks ties. No length normalisation,
LiteLLM transport, or reuse of the BPC prompt formulation is permitted. The mode is
mutually exclusive with BPC and leaves the separate default canary protocol unchanged.

Scoring must preserve the exact tokenised prompt context, including BOS, transfer
trailing prompt whitespace into the continuation, and fail closed on mismatched,
missing, non-finite, positive, or overlength token scores. Results are not eligible for
official storage or leaderboard aggregation because the official result identity does
not include this scoring mode. Local research outputs remain usable.

## Consequences

The mode needs separate caches and result identity dimensions so resumed work cannot
reuse default-scored outputs. EEE metadata records the mode explicitly while legacy
results default to false. Official admission and aggregation must reject or exclude this
mode before deduplication.
