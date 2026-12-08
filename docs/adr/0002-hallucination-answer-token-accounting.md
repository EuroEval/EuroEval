# 0002: Account for hallucinations on answer content tokens

- Status: Accepted
- Date: 2026-12-08

## Context

LettuceDetect returns answer token records that include terminal tokenizer
special tokens. Counting those records makes the score depend on output framing,
including for empty answers, rather than answer content.

## Options considered

- Count all returned records, preserving framing tokens in the metric.
- Exclude tokens declared special by the active tokenizer, without re-tokenizing
  answers or guessing token spellings.

## Decision

Use the active detector tokenizer's `all_special_tokens` metadata to exclude
matching records from both numerator and denominator. Preserve ordinary records,
including unknown-token placeholders, as content: when the tokenizer declares its
unknown token as special, exclude that token from the special-token filter because it
represents answer content rather than inserted framing. Retain the existing
`InvalidBenchmark` outcome when a cohort has no counted content tokens. Empty and
whitespace-only answers contribute neither hallucinations nor content tokens. Supported
refusals retain their detector labels; the metric does not measure answer completeness.

## Consequences

Scores measure hallucination across answer content tokens and are not diluted by
terminal or other tokenizer-declared special tokens. The existing empty-cohort
failure remains intact; tokenization and model inference behaviour are unchanged.
