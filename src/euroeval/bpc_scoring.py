"""Bits-per-character (BPC) scoring logic for language model evaluation.

This module provides functions for computing BPC scores from vLLM prompt_logprobs.
BPC is a character-level metric where lower scores indicate better performance.
"""

import collections.abc as c
import logging
import math
import typing as t

if t.TYPE_CHECKING:
    from vllm.outputs import RequestOutput

from .continuation_scoring import sum_continuation_logprobs
from .exceptions import InvalidModel
from .logging_utils import log_once
from .types import Tokeniser


def compute_bpc_scores_for_vllm_outputs(
    raw_outputs: c.Sequence["RequestOutput"], inputs: dict, tokeniser: Tokeniser
) -> list[float] | None:
    """Compute BPC scores from vLLM outputs.

    High-level wrapper that reads the pre-computed gold answer texts and computes BPC
    scores.

    Args:
        raw_outputs: Raw outputs from vLLM with prompt_logprobs.
        inputs:
            Model inputs containing the ``bpc_prompt``, ``bpc_answer_start``,
            ``bpc_answer_text`` and ``bpc_answer_char_count`` columns produced during
            dataset preparation.
        tokeniser: Tokeniser for tokenisation.

    Returns:
        BPC scores, or None if there are no answer texts to score.

    Raises:
        InvalidModel:
            If the active vLLM backend does not return per-token prompt logprobs,
            which are mandatory for BPC scoring (e.g. the Apple Metal plugin).
    """
    # The gold answer texts are derived once during dataset preparation and carried in
    # the `bpc_answer_text` column, guaranteeing they match the answers appended to
    # `bpc_prompt`. An absent column or all-empty texts means the task group has no
    # scoreable answer, so BPC is skipped.
    answer_texts = inputs.get("bpc_answer_text")
    if not answer_texts or all(answer == "" for answer in answer_texts):
        return None

    # Per-token prompt logprobs are mandatory for BPC. Some vLLM backends (notably the
    # Apple Metal plugin `vllm_metal`) do not compute them and return an empty or
    # degenerate structure (e.g. a single placeholder entry for a multi-token prompt),
    # so detect that and fail fast with clear guidance instead of silently reporting
    # infinite scores.
    backend_provides_prompt_logprobs = all(
        raw_output.prompt_logprobs is not None
        and raw_output.prompt_token_ids is not None
        and len(raw_output.prompt_logprobs) >= len(raw_output.prompt_token_ids)
        for raw_output in raw_outputs
    )
    if not backend_provides_prompt_logprobs:
        raise InvalidModel(
            "Bits-per-character (BPC) scoring requires per-token prompt logprobs, but "
            "the active vLLM backend did not return them. This is a known limitation "
            "of the Apple Metal plugin (`vllm_metal`), which does not compute prompt "
            "logprobs; BPC scoring is currently only supported on the CUDA vLLM "
            "backend."
        )

    return compute_bpc_scores(
        raw_outputs=raw_outputs,
        prompts=inputs["bpc_prompt"],
        answer_texts=answer_texts,
        answer_start_indices=inputs["bpc_answer_start"],
        tokeniser=tokeniser,
        answer_char_counts=inputs.get("bpc_answer_char_count"),
    )


def compute_bpc_scores(
    raw_outputs: c.Sequence["RequestOutput"],
    prompts: c.Sequence[str],
    answer_texts: c.Sequence[str],
    answer_start_indices: c.Sequence[int],
    tokeniser: Tokeniser,
    answer_char_counts: c.Sequence[int] | None = None,
) -> list[float]:
    """Compute bits-per-character scores from prompt_logprobs.

    BPC = -sum(log₂(P)) / num_chars. Lower is better. Typical range: 0.5-3.0.
    Logprobs are in natural log base, so we convert to log₂ and negate to get
    positive bits per character.

    This function extracts the logprobs for the answer portion only from the
    prompt_logprobs. The answer is assumed to be appended to the prompt.

    Args:
        raw_outputs: Raw outputs from vLLM model.generate() with prompt_logprobs.
        prompts: The full prompts (prompt + answer text).
        answer_texts: Ground truth answer texts that were appended to prompts.
        answer_start_indices: Pre-computed token indices where answers start in prompts.
        tokeniser: Tokeniser for tokenising prompts and answers.
        answer_char_counts (optional):
            The number of characters to divide each answer's bits by. Defaults to the
            length of each answer text when omitted. For token classification (NER) this
            is the entity-text character count rather than the full serialised-answer
            length, so the predictable JSON scaffolding does not dominate the score.

    Returns:
        BPC scores (positive floats, lower is better).
    """
    if answer_char_counts is None:
        answer_char_counts = [len(answer) for answer in answer_texts]

    bpc_scores: list[float] = []

    for idx, (
        raw_output,
        prompt,
        answer,
        answer_start_idx,
        answer_char_count,
    ) in enumerate(
        zip(
            raw_outputs, prompts, answer_texts, answer_start_indices, answer_char_counts
        )
    ):
        full_tokens = raw_output.prompt_token_ids
        if raw_output.prompt_logprobs is None or full_tokens is None:
            # Missing prompt_logprobs/token ids = infinite BPC (worst possible score)
            bpc_scores.append(float("inf"))
            continue

        # The gold answer is always the suffix of the prompt, so anchor the answer span
        # from the END of the tokens vLLM actually scored. Counting back by the number
        # of answer tokens is invariant both to leading special tokens that vLLM
        # prepends (e.g. BOS) and to any left-truncation of the prompt prefix when the
        # prompt exceeds the context window: both shift the absolute answer-start index
        # but never the number of trailing answer tokens. (Anchoring from the front
        # instead would misalign to infinity whenever the prefix length changed.)
        plain_prompt_length = len(tokeniser.encode(prompt, add_special_tokens=False))
        answer_token_count = max(0, plain_prompt_length - answer_start_idx)
        start_idx = max(0, len(full_tokens) - answer_token_count)

        total, tokens_scored = sum_continuation_logprobs(
            output=raw_output, start=start_idx
        )
        bpc = (
            -total / math.log(2) / max(1, answer_char_count)
            if tokens_scored
            else float("inf")
        )

        # Log the first scored example so the cloze formulation can be eyeballed: the
        # prompt should end with the bare question and the appended answer text, and the
        # answer span should cover exactly that answer.
        if idx == 0:
            scored_token_ids = full_tokens[start_idx:]
            scored_text = tokeniser.decode(scored_token_ids)
            log_once(
                "BPC (cloze) scoring of the first example:\n"
                f"  Full scored prompt: {prompt!r}\n"
                f"  Gold answer text: {answer!r}\n"
                f"  Answer start token index (prefix length / in scored sequence): "
                f"{answer_start_idx}/{start_idx}\n"
                f"  Decoded scored answer span: {scored_text!r}\n"
                f"  Answer tokens scored: {tokens_scored}, "
                f"characters divided by: {answer_char_count} "
                f"(full answer length: {len(answer)})\n"
                f"  Bits per character: {bpc:.4f}",
                level=logging.DEBUG,
            )

        bpc_scores.append(bpc)

    return bpc_scores
