"""Utility functions related to string manipulation or structuring."""

import collections.abc as c
import logging
import re
import typing as t

import demjson3
import numpy as np

from .constants import CLASSIFICATION_OUTPUT_KEY
from .exceptions import InvalidBenchmark, InvalidModel
from .logging_utils import log

#: Lowercase letters used for multiple-choice answer labels.
CHOICE_LETTERS = "abcdefghijklmnopqrstuvwxyz"


def clean_label_token(token: str, *, preserve_spaces: bool = False) -> str:
    """Lowercase a label token and clean its non-alphanumeric edges.

    Tokenisers use marker characters for word boundaries, but some markers (notably
    ``Ġ``) are Unicode letters and therefore need to be removed before checking
    alphanumeric edges. Literal spaces can optionally be retained for tokenisers whose
    decoded first token includes a prefix space.

    Args:
        token:
            The token to clean.
        preserve_spaces (optional):
            Whether literal spaces count as valid edge characters. Defaults to False.

    Returns:
        The lowercased token with non-alphanumeric edge characters removed.
    """
    leading_spaces = ""
    trailing_spaces = ""
    if preserve_spaces:
        token_without_leading_spaces = token.lstrip(" ")
        leading_spaces = token[: len(token) - len(token_without_leading_spaces)]
        token = token_without_leading_spaces
        token_without_trailing_spaces = token.rstrip(" ")
        trailing_spaces = token[len(token_without_trailing_spaces) :]
        token = token_without_trailing_spaces

    markers = ("##", "Ġ", "▁")
    while token:
        for marker in markers:
            if token.startswith(marker):
                token = token[len(marker) :]
                break
        else:
            if token[0].isalnum():
                break
            token = token[1:]

    token = token.lower()
    while token and not token[-1].isalnum():
        token = token[:-1]
    if not token:
        return ""
    return f"{leading_spaces}{token}{trailing_spaces}"


if t.TYPE_CHECKING:
    from .data_models import ModelIdComponents


def extract_classification_label(s: str) -> str | None:
    """Extract the final scalar classification label from a JSON object.

    Args:
        s:
            Model output, optionally containing reasoning before the JSON object.

    Returns:
        The JSON ``label`` value when it is a string, otherwise None.
    """
    matches = list(re.finditer(pattern=r"\{[^{}]*?\}", string=s, flags=re.DOTALL))
    for match in reversed(matches):
        try:
            value = demjson3.decode(txt=match.group())
        except demjson3.JSONDecodeError:
            continue
        if not isinstance(value, dict):
            continue
        label = value.get(CLASSIFICATION_OUTPUT_KEY)
        if isinstance(label, str):
            return label.strip()
    return None


def extract_json_dict_from_string(s: str) -> dict | None:
    """Extract a JSON dictionary from a string.

    Brace-delimited text that is not a JSON dictionary with string keys, such as a
    placeholder in the model's reasoning, is skipped in favour of the next candidate.

    Args:
        s:
            The string to extract the JSON dictionary from.

    Returns:
        The first JSON dictionary with string keys in the string, or None if there is
        none.
    """
    json_regex = r"\{[^{}]*?\}"
    json_matches = list(re.finditer(pattern=json_regex, string=s, flags=re.DOTALL))
    if not json_matches:
        log(
            "The model output does not contain any JSON dictionary, so cannot parse "
            f"it. Skipping. Here is the output: {s!r}",
            level=logging.DEBUG,
        )
        return None
    for json_match in json_matches:
        json_string = json_match.group()
        try:
            json_output = demjson3.decode(txt=json_string)
        except demjson3.JSONDecodeError:
            log(
                "The model output is not valid JSON, so cannot parse it. Skipping. "
                f"Here is the output: {json_string!r}",
                level=logging.DEBUG,
            )
            continue
        if not isinstance(json_output, dict):
            log(
                "The model output is not a JSON dictionary, so cannot parse "
                f"it. Skipping. Here is the output: {json_string!r}",
                level=logging.DEBUG,
            )
            continue
        if not all(isinstance(key, str) for key in json_output.keys()):
            log(
                "The model output is not a JSON dictionary with string keys, "
                "so cannot parse it. Skipping. Here is the output: "
                f"{json_string!r}",
                level=logging.DEBUG,
            )
            continue
        return json_output
    return None


def extract_multiple_choice_labels(
    prompt: str, candidate_labels: c.Sequence[str]
) -> c.Sequence[str]:
    """Extract multiple choice labels from a prompt.

    Args:
        prompt:
            The prompt to extract the labels from.
        candidate_labels:
            The candidate labels to look for in the prompt. If empty, the full
            alphabet is used as the candidate set so that community datasets with a
            variable number of choices (where no fixed label list is defined) still
            work correctly.

    Returns:
        The extracted labels.

    Raises:
        InvalidBenchmark:
            If no candidate labels could be found in the prompt.
    """
    # For community datasets with variable-length choices the label list may be empty.
    # In that case scan against the full alphabet so we pick up whatever letters the
    # preprocessing placed in the prompt (a. , b. , c. , …).
    effective_candidates = (
        candidate_labels if candidate_labels else list(CHOICE_LETTERS)
    )
    sample_candidate_labels: list[str] = list()
    for candidate_label in effective_candidates:
        candidate_label_match = re.search(
            pattern=rf"\b{candidate_label}\. ", string=prompt, flags=re.IGNORECASE
        )
        if candidate_label_match is not None:
            sample_candidate_labels.append(candidate_label)
    if not sample_candidate_labels:
        raise InvalidBenchmark(
            "Could not extract any candidate labels from the prompt. Please ensure "
            "that the candidate labels are present in the prompt, each followed by a "
            "dot and a space (e.g., 'a. '). The candidate labels are: "
            f"{', '.join(effective_candidates)}. Here is the prompt: {prompt!r}"
        )
    return sample_candidate_labels


def find_label_logprob_start(
    logprobs_list: c.Sequence[c.Sequence[tuple[str, float]]],
    value: str,
    generated_tokens: c.Sequence[str] | None = None,
) -> int | None:
    """Find the token position where a JSON label value starts.

    Prefer emitted tokens when available: an alternative matching the label can occur
    while the model is still emitting the JSON key. For providers that omit emitted
    tokens, match the complete value across alternatives as a fallback.

    Args:
        logprobs_list:
            Token alternatives in generated order.
        value:
            The decoded JSON label value.
        generated_tokens (optional):
            Actually emitted tokens, aligned with logprob positions. Defaults to None.

    Returns:
        The position of the JSON label value, or None when it cannot be recovered.
    """
    if generated_tokens is not None and len(generated_tokens) == len(logprobs_list):
        emitted = "".join(generated_tokens)
        key_pattern = rf'"{re.escape(CLASSIFICATION_OUTPUT_KEY)}"\s*:\s*"'
        matches = list(re.finditer(key_pattern, emitted))
        if matches:
            value_offset = matches[-1].end()
            offset = 0
            for index, token in enumerate(generated_tokens):
                offset += len(token)
                if offset > value_offset:
                    return index
        return None

    target = clean_label_token(value, preserve_spaces=True).lstrip()
    if not target:
        return None
    for start in range(len(logprobs_list)):
        offsets = {0}
        for position in range(start, len(logprobs_list)):
            pieces = {
                _normalise_logprob_piece(token, first=position == start)
                for token, _ in logprobs_list[position]
            }
            pieces.discard("")
            offsets = {
                offset + len(piece)
                for offset in offsets
                for piece in pieces
                if target.startswith(piece, offset)
            }
            if len(target) in offsets:
                return start
            if not offsets:
                break
    return None


def _normalise_logprob_piece(token: str, *, first: bool) -> str:
    """Normalise one logprob token while retaining label-internal spaces.

    Args:
        token: The token text to normalise.
        first: Whether this is the first token in a candidate label.

    Returns:
        The normalised token text.
    """
    has_boundary_marker = token.startswith(("Ġ", "▁"))
    piece = clean_label_token(token, preserve_spaces=True)
    if has_boundary_marker and piece and not piece.startswith(" "):
        piece = f" {piece}"
    return piece.lstrip() if first else piece


def scramble(text: str) -> str:
    """Scramble a string in a bijective manner.

    Args:
        text:
            The string to scramble.

    Returns:
        The scrambled string.
    """
    rng = np.random.default_rng(seed=4242)
    permutation = rng.permutation(x=len(text))
    scrambled = "".join(text[i] for i in permutation)
    return scrambled


def split_model_id(model_id: str) -> "ModelIdComponents":
    """Split a model ID into its components.

    Args:
        model_id:
            The model ID to split.

    Returns:
        The split model ID.

    Raises:
        InvalidModel:
            If the model ID is not valid.
    """
    # Importing here to avoid circular imports
    from .data_models import ModelIdComponents  # noqa: PLC0415

    # Attempt to extract the model ID, revision, and param using regex
    model_id_match = re.match(pattern=r"^[^@#]+", string=model_id)
    revision_match = re.search(pattern=r"@([^@#]+)", string=model_id)
    param_match = re.search(pattern=r"#([^@#]+)", string=model_id)

    # If we cannot extract the model ID, raise an error
    if model_id_match is None:
        raise InvalidModel(f"The model ID {model_id!r} is not valid.")
    model_id = model_id_match.group()

    # Extract the revision and param and return the result
    revision = revision_match.group(1) if revision_match is not None else "main"
    param = param_match.group(1) if param_match is not None else None
    return ModelIdComponents(model_id=model_id, revision=revision, param=param)


def unscramble(scrambled_text: str) -> str:
    """Unscramble a string in a bijective manner.

    Args:
        scrambled_text:
            The scrambled string to unscramble.

    Returns:
        The unscrambled string.
    """
    rng = np.random.default_rng(seed=4242)
    permutation = rng.permutation(x=len(scrambled_text))
    inverse_permutation = np.argsort(permutation)
    unscrambled = "".join(scrambled_text[i] for i in inverse_permutation)
    return unscrambled
