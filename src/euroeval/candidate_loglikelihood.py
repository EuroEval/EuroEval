"""Strict candidate-continuation scoring for classification experiments."""

import collections.abc as c
import math


def score_candidates(
    *,
    prompt: str,
    candidates: c.Sequence[str],
    tokenizer: object,
    scorer: c.Callable[[list[int]], c.Sequence[tuple[int, float] | None]],
    max_length: int,
) -> dict[str, float]:
    """Score complete candidate continuations using native token log probabilities.

    Joint tokenisation is validated against the prompt tokenisation to prevent
    boundary merges from silently changing the context. Trailing prompt whitespace
    is transferred to each continuation before tokenisation.

    Args:
        prompt: The complete prompt before a candidate label.
        candidates: Distinct, nonempty continuations in tie-breaking order.
        tokenizer: Tokeniser exposing ``encode(text, add_special_tokens=...)``.
        scorer: Scores actual token IDs in a prompt, returning ID/logprob pairs.
        max_length: Maximum permitted model context length.

    Returns:
        Raw sums of natural-log token probabilities, in candidate order.

    Raises:
        ValueError: If candidates are ambiguous, tokenisation is not prefix-safe,
            or scoring output is incomplete or invalid.
    """
    if not candidates or any(not candidate for candidate in candidates):
        raise ValueError("Candidate continuations must be nonempty")
    if len(set(candidates)) != len(candidates):
        raise ValueError("Candidate continuations must be distinct")
    whitespace = prompt[len(prompt.rstrip()) :]
    context = prompt.rstrip()
    context_ids = tokenizer.encode(context, add_special_tokens=True)
    results: dict[str, float] = {}
    for candidate in candidates:
        full_ids = tokenizer.encode(
            context + whitespace + candidate, add_special_tokens=True
        )
        if full_ids[: len(context_ids)] != context_ids:
            raise ValueError(
                "Prompt and continuation tokenisation are not prefix-compatible"
            )
        continuation_ids = full_ids[len(context_ids) :]
        if not continuation_ids:
            raise ValueError("Candidate continuation produced no tokens")
        if len(full_ids) > max_length:
            raise ValueError("Candidate exceeds model context length")
        entries = scorer(full_ids)
        if len(entries) != len(full_ids):
            raise ValueError("Scorer returned an unexpected token count")
        values: list[float] = []
        for expected_id, entry in zip(full_ids, entries, strict=True):
            if entry is None or entry[0] != expected_id:
                raise ValueError("Scorer returned missing or mismatched token IDs")
            value = entry[1]
            if not math.isfinite(value) or value > 0:
                raise ValueError(
                    "Token log probabilities must be finite and nonpositive"
                )
            values.append(value)
        results[candidate] = sum(values[-len(continuation_ids) :])
    return results
