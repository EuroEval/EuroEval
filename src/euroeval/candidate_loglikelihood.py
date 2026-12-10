"""Strict log-likelihood scoring of complete candidate continuations."""

import collections.abc as c
import math
import typing as t

from .continuation_scoring import sum_continuation_logprobs
from .enums import TaskGroup

if t.TYPE_CHECKING:
    from vllm.outputs import RequestOutput

CANDIDATE_TASK_GROUPS = frozenset(
    {TaskGroup.SEQUENCE_CLASSIFICATION, TaskGroup.MULTIPLE_CHOICE_CLASSIFICATION}
)


class TokenEncoder(t.Protocol):
    """Encode a string with the model's special-token policy."""

    def __call__(self, text: str, /, *, add_special_tokens: bool) -> list[int]:
        """Return the encoded token IDs.

        Args:
            text: Input text.
            add_special_tokens: Whether to include the model's special tokens.

        Returns:
            Token IDs in order.
        """
        ...


def score_candidates(
    *,
    prompts: c.Sequence[str],
    candidates: c.Sequence[c.Sequence[str]],
    encode: TokenEncoder,
    scorer: c.Callable[[list[list[int]]], c.Iterable["RequestOutput"]],
    max_length: int,
) -> list[dict[str, float]]:
    """Score complete continuations, retaining each row's candidate order.

    Joint tokenisation must preserve the encoded context, including BOS. Trailing
    prompt whitespace belongs to the scored continuation. Validate the entire batch
    before requesting token probabilities.

    Args:
        prompts: One few-shot or zero-shot prompt per row.
        candidates: Distinct, nonempty continuations for each prompt.
        encode: The model tokenizer's encode method.
        scorer: Scores explicit token sequences in order, returning native prompt
            IDs and per-position log probabilities.
        max_length: Maximum prompt length, excluding any throwaway generated token.

    Returns:
        Per-row raw sums of natural-log token probabilities, in candidate order.

    Raises:
        ValueError: If tokenisation or log probabilities cannot be aligned exactly.
    """
    token_ids: list[list[int]] = []
    context_lengths: list[int] = []
    for prompt, row in zip(prompts, candidates, strict=True):
        if not row or any(not candidate.strip() for candidate in row):
            raise ValueError("Candidate continuations must be nonempty")
        if len(set(row)) != len(row):
            raise ValueError("Candidate continuations must be distinct")
        context_ids = encode(prompt.rstrip(), add_special_tokens=True)
        if not context_ids:
            raise ValueError("Candidate scoring requires a nonempty token context")
        for candidate in row:
            full_ids = encode(prompt + candidate, add_special_tokens=True)
            if full_ids[: len(context_ids)] != context_ids:
                raise ValueError(
                    "Prompt and continuation are not token-prefix compatible"
                )
            if len(full_ids) == len(context_ids):
                raise ValueError("Candidate continuation produced no tokens")
            if len(full_ids) > max_length:
                raise ValueError("Candidate exceeds model context length")
            token_ids.append(full_ids)
            context_lengths.append(len(context_ids))

    sums = [
        sum_continuation_logprobs(output=output, start=start, expected_token_ids=ids)[0]
        for ids, start, output in zip(
            token_ids, context_lengths, scorer(token_ids), strict=True
        )
    ]
    return _collect_scores(candidates=candidates, sums=sums)


def _collect_scores(
    candidates: c.Sequence[c.Sequence[str]], sums: list[float]
) -> list[dict[str, float]]:
    """Reassociate the flat scores with their original rows.

    Args:
        candidates: Ordered continuations per row.
        sums: Scores in flattened candidate order.

    Returns:
        Candidate scores by row.
    """
    scores = iter(sums)
    return [{candidate: next(scores) for candidate in row} for row in candidates]


def select_candidate_label(labels: c.Sequence[str], scores: dict[str, float]) -> str:
    """Select the highest-scoring canonical label with stable, ordered ties.

    Args:
        labels: Canonical labels in candidate order.
        scores: Raw log-likelihood per canonical label.

    Returns:
        The winning canonical label, unchanged.

    Raises:
        ValueError: If the candidate labels or scores are incomplete or invalid.
    """
    if (
        not labels
        or any(not label for label in labels)
        or len(set(labels)) != len(labels)
        or not isinstance(scores, dict)
        or set(labels) != scores.keys()
        or any(
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
            or score > 0
            for score in scores.values()
        )
    ):
        raise ValueError("Invalid candidate log-likelihood scores or labels")
    return max(labels, key=scores.__getitem__)
