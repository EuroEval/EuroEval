"""Reduce native prompt log probabilities to actual-token continuation scores."""

import collections.abc as c
import math
import typing as t
from itertools import islice

if t.TYPE_CHECKING:
    from vllm.outputs import RequestOutput


def sum_continuation_logprobs(
    output: "RequestOutput",
    start: int,
    *,
    expected_token_ids: c.Sequence[int] | None = None,
) -> tuple[float, int]:
    """Sum the returned log probabilities for actual tokens in the suffix.

    Args:
        output: Native prompt IDs and aligned per-position log probabilities.
        start: Index of the first token of the continuation in those IDs.
        expected_token_ids: If supplied, require exact prompt alignment and finite,
            nonpositive probabilities for every continuation token. Otherwise trust
            the returned token IDs, skip missing entries, and accept raw floats.

    Returns:
        Sum of natural-log probabilities and number of tokens scored.

    Raises:
        ValueError: If a strict score cannot be computed exactly.
    """
    token_ids = output.prompt_token_ids
    logprobs = output.prompt_logprobs
    strict = expected_token_ids is not None
    if strict and (token_ids != expected_token_ids or logprobs is None):
        raise ValueError("vLLM returned mismatched prompt IDs or no prompt logprobs")
    if token_ids is None or logprobs is None:
        return 0.0, 0
    if strict and len(logprobs) != len(token_ids):
        raise ValueError("Scorer returned an unexpected token count")

    total = 0.0
    count = 0
    first = 0 if strict else start
    for index, (token_id, entries) in enumerate(
        islice(zip(token_ids, logprobs), first, None), start=first
    ):
        if strict and entries is not None and not isinstance(entries, dict):
            raise ValueError("Scorer returned malformed prompt log probabilities")
        if (
            not isinstance(entries, dict)
            or token_id not in entries
            or (strict and entries[token_id] is None)
        ):
            if strict and index >= start:
                raise ValueError(
                    "Scorer returned missing continuation log probabilities"
                )
            continue
        entry = entries[token_id]
        if hasattr(entry, "logprob"):
            value = entry.logprob
        elif strict:
            raise ValueError("Scorer returned an invalid prompt log probability")
        else:
            value = float(entry)
        if index < start:
            continue
        if strict and (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value > 0
        ):
            raise ValueError("Token log probabilities must be finite and nonpositive")
        total += value
        count += 1
    if strict and not math.isfinite(total):
        raise ValueError("Continuation score must be finite")
    return total, count
