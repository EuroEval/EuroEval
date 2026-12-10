# ADR 0007: Candidate log-likelihood classification

- Status: Accepted
- Date: 2026-12-09

## Context

The default classification protocol extracts a label from generated text and token
log probabilities. That does not measure the probability of a complete label, which
matters when labels share a token prefix or span different numbers of tokens. BPC
answers a different question: it scores the gold answer as text and removes the
options from multiple-choice prompts. Researchers need to compare full candidate
continuations without making their scores interchangeable with official results.

## Options considered

- Extend generated-label extraction. This keeps one protocol, but generated text and
  its alternatives do not provide the conditional probability of every complete label.
- Reuse BPC or normalise by continuation length. Both change the research question:
  the desired prediction is the most probable complete candidate, not the most
  probable average token or the score of the gold answer.
- Add an opt-in protocol using explicit token-ID prompts and native vLLM prompt
  log probabilities. This scores each candidate without falling back to LiteLLM,
  truncation, or a different tokenisation.
- Send BPC as explicit token IDs too. This would require reproducing vLLM's text
  tokenisation and special-token handling after BPC's existing truncation and on
  context-length retries. Sharing that preparation would change the BPC protocol.

## Decision

Offer candidate log-likelihood for base decoders on sequence and multiple-choice
classification only, mutually exclusive with BPC. Use the plain base prompt with any
few-shot demonstrations and the row's displayed options intact. Select the canonical
label with the highest raw sum of natural-log continuation probabilities, breaking ties
in candidate order. Transfer trailing prompt whitespace to the scored continuation
and require the encoded context, including BOS when present, to be an exact prefix of
the jointly encoded sequence. Discard vLLM's one required generated token. Missing
probabilities outside the continuation, such as at the first prompt token, are normal;
missing, mismatched, non-finite, or positive continuation probabilities, and requests
that exceed the context budget, abort the result record.

Share native prompt-logprob request execution and actual-token accumulation with
BPC, but keep prompt preparation and score interpretation separate. Both modes
reserve one throwaway token and use the loaded vLLM engine and LoRA adapter.
Candidate scoring checks the returned IDs and lengths against the explicit request;
BPC keeps text requests, its existing context truncation and retries, and anchors the
answer to the suffix of the returned token IDs. BPC continues to allow individual
missing positions when the backend supports prompt logprobs, then normalises the
gold answer's sum by character count; candidate scoring requires the complete
continuation and selects by the unnormalised sum.

Require one unmodified, terminal `{label}` slot so the continuation fills the same
slot as a demonstration label. Use structured choice metadata when available. For
preformatted rows, use the localised choices heading or, for older rows without one,
a contiguous terminal `a.`, `b.`, … list. Reject ambiguous blocks rather than infer
choices from the passage. Case-fold dynamic multiple-choice labels for metric
comparison without changing configured canonical label identities.

## Consequences

Research outputs have their own cache and local result identity. EEE records mark the
research mode in `eval_library.additional_details`; misplaced or malformed markers
are rejected, and absence denotes the default. Canary cache matches do not depend on
either candidate or BPC mode. The official store and volunteer protocol keep their
four-dimensional identity. They reject candidate-scored inputs, and leaderboards
exclude those records before deduplication, score aggregation, or metadata extraction.
Strict token alignment can make individual tokenizer/prompt combinations unsupported
rather than silently changing the prompt or scoring a partial evaluation.
