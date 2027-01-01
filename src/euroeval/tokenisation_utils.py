"""Utility functions related to tokenisation."""

import collections.abc as c
import logging
import typing as t

import torch
from transformers import BatchEncoding

from .caching_utils import cache_arguments
from .constants import BOS_TOKENS, EOS_TOKENS, PAD_TOKENS
from .enums import GenerativeType
from .exceptions import InvalidModel
from .logging_utils import log, log_once
from .string_utils import clean_label_token
from .types import Tokeniser

try:
    from transformers.tokenization_mistral_common import MistralCommonTokenizer
except ImportError:
    from transformers.tokenization_mistral_common import MistralCommonBackend as MCB

    MistralCommonTokenizer = MCB

if t.TYPE_CHECKING:
    from transformers.tokenization_utils_base import PreTrainedTokenizerBase

    from .data_models import DatasetConfig, ModelConfig


def get_bos_token(tokeniser: Tokeniser) -> tuple[str, int] | tuple[None, None]:
    """Get the beginning-of-sequence token from a tokeniser.

    Args:
        tokeniser:
            The tokeniser.

    Returns:
        A pair (token, token_id) representing the beginning-of-sequence token and its
        token ID, or (None, None) if no BOS token is found.
    """
    if isinstance(tokeniser.bos_token, str) and isinstance(tokeniser.bos_token_id, int):
        return tokeniser.bos_token, tokeniser.bos_token_id

    vocab: dict[str, int] = tokeniser.get_vocab()

    for candidate_bos_token in BOS_TOKENS:
        if candidate_bos_token in vocab:
            bos_token = candidate_bos_token
            bos_token_id = vocab[bos_token]
            break
    else:
        log_once(
            "The model does not have a beginning-of-sequence token. Please ensure that "
            "this has been set in the tokeniser's configuration. Using no BOS token."
            " This may lead to unexpected behavior in the model.",
            level=logging.WARNING,
        )
        return None, None

    log_once(
        f"Beginning-of-sequence token was not set, but detected it as {bos_token!r} "
        f"with ID {bos_token_id}.",
        level=logging.DEBUG,
    )
    return bos_token, bos_token_id


def get_effective_max_length(
    tokeniser: "PreTrainedTokenizerBase", model_max_length: int
) -> int:
    """Return the effective upper bound on tokenised sequence length.

    Uses the aligned `tokeniser.model_max_length` when bounded so dynamic collator
    rounding can never pad beyond the forward-pass-verified context limit set by
    `align_model_and_tokeniser`.

    Args:
        tokeniser:
            The aligned model tokeniser.
        model_max_length:
            The model's reported maximum context length (or -1 if unknown).

    Returns:
        The effective maximum sequence length, or -1 if unbounded.
    """
    tokeniser_max = getattr(tokeniser, "model_max_length", None)
    bounded_tokeniser_max = (
        tokeniser_max
        if isinstance(tokeniser_max, int)
        and not isinstance(tokeniser_max, bool)
        and 0 < tokeniser_max < int(1e30)
        else None
    )
    if bounded_tokeniser_max is not None and model_max_length > 0:
        return min(bounded_tokeniser_max, model_max_length)
    if bounded_tokeniser_max is not None:
        return bounded_tokeniser_max
    return model_max_length


def get_end_of_chat_token_ids(
    tokeniser: Tokeniser, generative_type: GenerativeType | None
) -> c.Sequence[int] | None:
    """Get the end token ID for chat models.

    This is only relevant for tokenisers with a chat template.

    Args:
        tokeniser:
            The tokeniser.
        generative_type:
            The generative type, or None if not available.

    Returns:
        The token IDs used to end chats, or None if the tokeniser does not have a chat
        template or if no end-of-chat token could be found.

    Raises:
        InvalidModel:
            If the tokeniser does not have a chat template.
    """
    if generative_type == GenerativeType.BASE:
        return None

    user_message: dict[str, str] = dict(role="user", content="X")
    try:
        token_ids = apply_chat_template(
            conversation=[user_message],
            tokeniser=tokeniser,
            tokenise=True,
            add_generation_prompt=False,
            enable_thinking=generative_type == GenerativeType.REASONING,
        )
    except InvalidModel as e:
        if "does not have a chat template" in str(e):
            return None
        raise e

    assert isinstance(token_ids, (BatchEncoding, list)), (
        f"Expected token_ids to be a BatchEncoding or list, but got {type(token_ids)}.",
    )

    if isinstance(token_ids, BatchEncoding):
        token_ids = token_ids.input_ids

    assert isinstance(token_ids, list), (
        f"Expected token_ids to be a list, but got {type(token_ids)}.",
    )

    for idx, token in enumerate(tokeniser.convert_ids_to_tokens(token_ids)):
        if "X" in token:
            x_token_index = idx
            break
    else:
        log(
            "Could not locate the end-of-chat token for the model.", level=logging.DEBUG
        )
        return None

    end_of_chat_tokens = token_ids[x_token_index + 1 :]
    if len(end_of_chat_tokens) == 0:
        log(
            "The end-of-chat token seems to be empty for the model.",
            level=logging.DEBUG,
        )
        return None

    log_once(
        f"Detected end-of-chat token IDs as {end_of_chat_tokens}, corresponding to "
        f"tokens {tokeniser.convert_ids_to_tokens(end_of_chat_tokens)}.",
        level=logging.DEBUG,
    )
    return end_of_chat_tokens


def apply_chat_template(
    conversation: list[dict[str, str]],
    tokeniser: Tokeniser,
    tokenise: bool,
    add_generation_prompt: bool,
    **extra_kwargs,
) -> str | list[int]:
    """Apply the chat template to a prompt.

    Args:
        conversation:
            The conversation to apply the chat template to.
        tokeniser:
            The tokeniser.
        tokenise:
            Whether to tokenise the resulting prompt, returning a list of token IDs
            instead of a string.
        add_generation_prompt:
            Whether to add a generation prompt at the end of the conversation. This is
            only relevant for regular Hugging Face tokenisers, as Mistral tokenisers
            always add a generation prompt.
        **extra_kwargs:
            Extra keyword arguments to pass to the tokeniser's `apply_chat_template`
            method. Only relevant for regular Hugging Face tokenisers.

    Returns:
        The prompt with the chat template applied, either as a string or a list of
        token IDs, depending on the value of `tokenise`.

    Raises:
        InvalidModel:
            If the tokeniser does not have a chat template.
    """
    # Ensure that the first user message is not empty, as this can cause issues with
    # Jinja2
    conversation[0]["content"] = conversation[0]["content"] or " "

    if not has_chat_template(tokeniser=tokeniser):
        raise InvalidModel(
            "The tokeniser does not have a chat template, so cannot apply it."
        )
    elif isinstance(tokeniser, MistralCommonTokenizer):
        templated_prompt = tokeniser.apply_chat_template(
            conversation=conversation, tokenize=tokenise
        )
    else:
        templated_prompt = tokeniser.apply_chat_template(
            conversation=conversation,
            add_generation_prompt=add_generation_prompt,
            tokenize=tokenise,
            **extra_kwargs,
        )
    return templated_prompt  # ty: ignore[invalid-return-type]


def has_chat_template(tokeniser: Tokeniser) -> bool:
    """Check if a tokeniser has a chat template.

    Args:
        tokeniser:
            The tokeniser.

    Returns:
        Whether the tokeniser has a chat template.
    """
    if isinstance(tokeniser, MistralCommonTokenizer):
        log_once(
            "The tokeniser is a Mistral tokeniser, so assuming that the model is "
            "instruction tuned.",
            level=logging.DEBUG,
        )
        return True
    elif hasattr(tokeniser, "chat_template"):
        has_template = tokeniser.chat_template is not None
        if has_template:
            log_once(
                "The tokeniser has a chat template, so assuming that the model is "
                "instruction tuned.",
                level=logging.DEBUG,
            )
        return has_template
    else:
        log_once(
            "We cannot find a chat template for the tokeniser, so assuming that the "
            "model isn't instruction tuned.",
            level=logging.DEBUG,
        )
        return False


def get_eos_token(tokeniser: Tokeniser) -> tuple[str, int] | tuple[None, None]:
    """Get the end-of-sequence token from a tokeniser.

    Args:
        tokeniser:
            The tokeniser.

    Returns:
        A pair (token, token_id) representing the end-of-sequence token and its token
        ID, or (None, None) if no EOS token is found.
    """
    if isinstance(tokeniser.eos_token, str) and isinstance(tokeniser.eos_token_id, int):
        return tokeniser.eos_token, tokeniser.eos_token_id

    vocab: dict[str, int] = tokeniser.get_vocab()

    for candidate_eos_token in EOS_TOKENS:
        if candidate_eos_token in vocab:
            eos_token = candidate_eos_token
            eos_token_id = vocab[eos_token]
            break
    else:
        log_once(
            "The model does not have an end-of-sequence token. Please ensure that this "
            "has been set in the tokeniser's configuration. Using no EOS token. This "
            "may lead to unexpected behavior in the model.",
            level=logging.WARNING,
        )
        return None, None

    log_once(
        f"End-of-sequence token was not set, but detected it as {eos_token!r} with "
        f"ID {eos_token_id}.",
        level=logging.WARNING,
    )
    return eos_token, eos_token_id


@cache_arguments("dataset_config", "model_config")
def get_first_label_token_mapping(
    dataset_config: "DatasetConfig",
    model_config: "ModelConfig",
    tokeniser: Tokeniser | None,
    generative_type: "GenerativeType | None",
    log_metadata: bool,
) -> dict[str, str] | bool:
    """Check if the model should output scores.

    Args:
        dataset_config:
            The dataset configuration.
        model_config:
            The model configuration.
        tokeniser:
            The tokeniser, or None if not available.
        generative_type:
            The generative type, or None if not available.
        log_metadata:
            Whether to log metadata.

    Returns:
        A mapping from labels to the first token in each label, or alternatively a
        Boolean value indicating whether the model should output scores (if the mapping
        is outputted then the model will always output scores).
    """
    if generative_type == GenerativeType.REASONING:
        if log_metadata:
            log_once(
                f"The model {model_config.model_id!r} is a reasoning model and "
                "thus does not support logprobs, so we do not enable it.",
                level=logging.DEBUG,
            )
        return False
    elif not (dataset_config.task.uses_logprobs and dataset_config.labels):
        if log_metadata:
            log_once(
                "We will not use logprobs with the model, since the dataset does not "
                "have labels.",
                level=logging.DEBUG,
            )
        return False
    elif tokeniser is None:
        if log_metadata:
            log_once(
                f"We will use logprobs with the model {model_config.model_id!r} "
                "since the dataset supports it and no tokeniser is available.",
                level=logging.DEBUG,
            )
        return True

    local_labels = [
        dataset_config.prompt_label_mapping[label].strip()
        for label in dataset_config.labels
    ]

    # Tokenise some text containing each label, which we will use to extract the
    # first token of each label
    all_tokens: c.Sequence[c.Sequence[str | list[str]]]
    if not has_chat_template(tokeniser=tokeniser):
        all_tokens = [
            [
                tokeniser.decode(token_id)
                for token_id in _label_token_ids_via_encode(
                    label=label, local_labels=local_labels, tokeniser=tokeniser
                )
            ]
            for label in local_labels
        ]
    else:
        enable_thinking = generative_type == GenerativeType.REASONING
        all_token_ids: list[list[int]] = []
        for label in local_labels:
            token_ids = _label_token_ids_via_chat_diff(
                label=label, tokeniser=tokeniser, enable_thinking=enable_thinking
            )
            if token_ids is None:
                log_once(
                    f"Could not isolate label {label!r} via chat-template diff, so "
                    "encoding the label alone instead.",
                    level=logging.DEBUG,
                )
                token_ids = _label_token_ids_via_encode(
                    label=label, local_labels=local_labels, tokeniser=tokeniser
                )
            all_token_ids.append(token_ids)
        all_tokens = [
            tokeniser.convert_ids_to_tokens(ids=token_ids)
            for token_ids in all_token_ids
        ]

    all_tokens = [
        [
            clean_label_token(
                token if isinstance(token, str) else "".join(token),
                preserve_spaces=True,
            )
            for token in token_list
        ]
        for token_list in all_tokens
    ]

    # Extract the first matching prefix token of each label within the isolated span
    first_tokens: list[str] = list()
    for token_list, label in zip(all_tokens, local_labels):
        matching_token = _pick_matching_label_token(token_list=token_list, label=label)
        if matching_token is None:
            if log_metadata:
                log_once(
                    f"No matching token found in token_list for label {label!r}, so "
                    "we will not use logprobs with the model.",
                    level=logging.DEBUG,
                )
            return False
        first_tokens.append(matching_token)

    # Build a mapping from labels to the first token in each label if the first
    # tokens are distinct
    if len(first_tokens) == len(set(first_tokens)):
        mapping = {
            label: first_token for label, first_token in zip(local_labels, first_tokens)
        }
        if log_metadata:
            log_once(
                "Using logprobs as evaluation strategy for the model, with the "
                f"following mapping from labels to their first token: {mapping}.",
                level=logging.DEBUG,
            )
        return mapping
    else:
        if log_metadata:
            log_once(
                "We will not use logprobs with the model since the first tokens of the "
                "labels are not distinct. The first tokens for the labels "
                f"{local_labels} are {first_tokens}",
                level=logging.DEBUG,
            )
        return False


def _label_token_ids_via_chat_diff(
    label: str, tokeniser: Tokeniser, enable_thinking: bool
) -> list[int] | None:
    """Isolate label token ids by diffing chat templates with/without the label.

    Scanning the full templated conversation for ``label.startswith(tok)`` can match
    tokens from the system prompt (e.g. stray ``p`` / ``n``), which breaks structured
    logprob scoring for instruction-tuned models. Prefer the token span that appears
    only when the assistant message contains the label.

    Args:
        label:
            The label string to isolate.
        tokeniser:
            The tokeniser.
        enable_thinking:
            Whether to enable thinking tokens in the chat template.

    Returns:
        The token ids belonging to ``label``, or None if the diff is empty/inconsistent
        (caller should fall back to encoding the label alone).
    """
    try:
        label_template_token_ids = _normalize_token_ids(
            token_ids=apply_chat_template(
                conversation=_label_conversation(assistant_content=label),
                tokeniser=tokeniser,
                tokenise=True,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        )
        empty_template_token_ids = _normalize_token_ids(
            token_ids=apply_chat_template(
                conversation=_label_conversation(assistant_content=""),
                tokeniser=tokeniser,
                tokenise=True,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        )
    except Exception as exc:
        log_once(
            f"Chat-template diff failed for label {label!r}: {exc!s}.",
            level=logging.DEBUG,
        )
        return None

    if not label_template_token_ids:
        return None

    common_prefix_length = _common_prefix_len(
        first_token_ids=label_template_token_ids,
        second_token_ids=empty_template_token_ids,
    )
    common_suffix_length = _common_suffix_len(
        first_token_ids=label_template_token_ids,
        second_token_ids=empty_template_token_ids,
        first_start_index=common_prefix_length,
        second_start_index=common_prefix_length,
    )
    label_span_end = len(label_template_token_ids) - common_suffix_length
    if label_span_end <= common_prefix_length:
        return None
    return label_template_token_ids[common_prefix_length:label_span_end]


def _common_prefix_len(
    first_token_ids: c.Sequence[int], second_token_ids: c.Sequence[int]
) -> int:
    """Return the length of the common prefix of two token-id sequences.

    Args:
        first_token_ids:
            The first sequence of token ids.
        second_token_ids:
            The second sequence of token ids.

    Returns:
        The number of leading token ids shared by both sequences.
    """
    maximum_prefix_length = min(len(first_token_ids), len(second_token_ids))
    common_prefix_length = 0
    while (
        common_prefix_length < maximum_prefix_length
        and first_token_ids[common_prefix_length]
        == second_token_ids[common_prefix_length]
    ):
        common_prefix_length += 1
    return common_prefix_length


def _common_suffix_len(
    first_token_ids: c.Sequence[int],
    second_token_ids: c.Sequence[int],
    *,
    first_start_index: int,
    second_start_index: int,
) -> int:
    """Return the length of the common suffix outside already-matched prefixes.

    Args:
        first_token_ids:
            The first sequence of token ids.
        second_token_ids:
            The second sequence of token ids.
        first_start_index:
            Index in ``first_token_ids`` after which suffix matching may begin (usually
            the common prefix length, so the prefix is not counted again).
        second_start_index:
            Index in ``second_token_ids`` after which suffix matching may begin.

    Returns:
        The number of trailing token ids shared by both sequences, excluding tokens
        already covered by the prefix bounds.
    """
    common_suffix_length = 0
    while (
        len(first_token_ids) - 1 - common_suffix_length >= first_start_index
        and len(second_token_ids) - 1 - common_suffix_length >= second_start_index
        and first_token_ids[len(first_token_ids) - 1 - common_suffix_length]
        == second_token_ids[len(second_token_ids) - 1 - common_suffix_length]
    ):
        common_suffix_length += 1
    return common_suffix_length


def _label_conversation(assistant_content: str) -> list[dict[str, str]]:
    """Build the conversation used to probe first tokens of classification labels.

    Args:
        assistant_content:
            The assistant message content, usually a label or an empty string.

    Returns:
        A three-turn conversation ending in a user message, as required by Mistral
        tokenisers.
    """
    return [
        dict(role="user", content=""),
        dict(role="assistant", content=assistant_content),
        # Adding extra user message as Mistral tokenisers require conversations to end
        # with a user message
        dict(role="user", content=""),
    ]


def _normalize_token_ids(token_ids: object) -> list[int]:
    """Normalise HF / BatchEncoding token id outputs to a flat list of ints.

    Args:
        token_ids:
            Token ids as a list, nested list, tensor, or BatchEncoding-like object.

    Returns:
        A flat list of integer token ids.
    """
    if isinstance(token_ids, BatchEncoding):
        token_ids = token_ids.input_ids
    elif hasattr(token_ids, "input_ids"):
        token_ids = token_ids.input_ids
    to_list_method = getattr(token_ids, "tolist", None)
    if callable(to_list_method) and not isinstance(token_ids, (list, tuple)):
        token_ids = to_list_method()
    if isinstance(token_ids, list) and token_ids and isinstance(token_ids[0], list):
        token_ids = token_ids[0]
    assert isinstance(token_ids, list), (
        f"Expected token_ids to be a list, but got {type(token_ids)}."
    )
    return [int(token_id) for token_id in token_ids]


def _label_token_ids_via_encode(
    label: str, local_labels: c.Sequence[str], tokeniser: Tokeniser
) -> list[int]:
    """Encode a label alone, matching the no-chat-template first-token path.

    Args:
        label:
            The label string to encode.
        local_labels:
            All labels, used to decide whether a prefix space is required.
        tokeniser:
            The tokeniser.

    Returns:
        The token ids of ``label``.
    """
    add_prefix_space = should_prefix_space_be_added_to_labels(
        labels_to_be_generated=local_labels, tokeniser=tokeniser
    )
    return _normalize_token_ids(
        token_ids=tokeniser.encode(
            text=f" {label}" if add_prefix_space else label, add_special_tokens=False
        )
    )


def should_prefix_space_be_added_to_labels(
    labels_to_be_generated: c.Sequence[str], tokeniser: Tokeniser
) -> bool:
    """Determine if we should add a prefix space to the labels.

    This is the case if the prompts are stripped and the tokeniser doesn't
    automatically add prefix whitespaces to the labels.

    Args:
        labels_to_be_generated:
            The labels that are to be generated.
        tokeniser:
            The tokeniser used to tokenise the labels.

    Returns:
        Whether we should add a prefix space to the labels.
    """
    if not should_prompts_be_stripped(
        labels_to_be_generated=labels_to_be_generated, tokeniser=tokeniser
    ):
        return False

    whitespace_token = tokeniser.convert_ids_to_tokens(
        ids=tokeniser(" ", add_special_tokens=False).input_ids[0]
    )[0]

    add_prefix_space = True
    for label in labels_to_be_generated:
        label_tokens = tokeniser(label, add_special_tokens=False).input_ids
        if isinstance(label_tokens, torch.Tensor):
            label_tokens = list(label_tokens.squeeze(0))
        first_label_token: int = int(label_tokens[0])
        first_character_of_label = tokeniser.convert_ids_to_tokens(first_label_token)[0]
        has_prefix_space = first_character_of_label == whitespace_token
        if has_prefix_space:
            add_prefix_space = False
            break

    return add_prefix_space


def should_prompts_be_stripped(
    labels_to_be_generated: c.Sequence[str], tokeniser: Tokeniser
) -> bool:
    """Determine if we should strip the prompts for few-shot evaluation.

    This is the case if the tokeniser needs to include the space as part of the label
    token. The strategy is thus to tokenise a label with a preceeding colon (as in the
    prompts), i.e., ": positive", and check if the tokenisation starts with the tokens
    of ": ". If this is the case, then we should not strip the prompts, since the
    tokeniser produces the whitespace token separately.

    Args:
        labels_to_be_generated:
            The labels that are to be generated.
        tokeniser:
            The tokeniser used to tokenise the labels.

    Returns:
        Whether we should strip the prompts.
    """
    strip_prompts = True
    for label in labels_to_be_generated:
        colon_tokens = tokeniser(": ", add_special_tokens=False).input_ids
        label_tokens = tokeniser(": " + label, add_special_tokens=False).input_ids

        if isinstance(colon_tokens, torch.Tensor):
            colon_tokens = list(colon_tokens.squeeze(0))
        if isinstance(label_tokens, torch.Tensor):
            label_tokens = list(label_tokens.squeeze(0))

        label_tokens_start_with_colon_tokens = (
            label_tokens[: len(colon_tokens)] == colon_tokens
        )
        if label_tokens_start_with_colon_tokens:
            strip_prompts = False

    return strip_prompts


def _pick_matching_label_token(token_list: c.Sequence[str], label: str) -> str | None:
    """Pick the first cleaned token that is a prefix of ``label``.

    Args:
        token_list:
            Cleaned tokens from the isolated label span (or the encoded label).
        label:
            The label string to match.

    Returns:
        The first matching token, or None if no token is a prefix of ``label``.
    """
    lowercase_label = label.lower()
    for token in token_list:
        cleaned_token = token.strip() if token else ""
        if cleaned_token and lowercase_label.startswith(cleaned_token):
            return token
    return None


def get_pad_to_multiple_of(device: torch.device, model_max_length: int) -> int | None:
    """Return a safe dynamic-padding multiple for the target device.

    Rounding batch sequence lengths to a coarse multiple avoids frequent graph
    recompilation on Apple Silicon MPS and aligns tensor widths on CUDA/CPU, while
    ensuring padding never exceeds `model_max_length`.

    Args:
        device:
            The target PyTorch device.
        model_max_length:
            The maximum supported sequence length for the model.

    Returns:
        A padding multiple that evenly divides `model_max_length`, or None if none of
        the preferred multiples divide it.
    """
    preferred = (32, 16, 8) if device.type == "mps" else (8,)
    for multiple in preferred:
        if model_max_length >= multiple and model_max_length % multiple == 0:
            return multiple
    return None


def get_pad_token(tokeniser: Tokeniser) -> tuple[str, int] | tuple[None, None]:
    """Get the padding token from a tokeniser.

    Args:
        tokeniser:
            The tokeniser.

    Returns:
        A pair (token, token_id) representing the padding token and its token ID, or
        (None, None) if no padding token is found.
    """
    # If the tokeniser already has a padding token, return it
    if tokeniser.pad_token is not None and tokeniser.pad_token_id is not None:
        assert isinstance(tokeniser.pad_token, str), (
            "Expected tokeniser.pad_token to be a string, but got "
            f"{type(tokeniser.pad_token)}."
        )
        assert isinstance(tokeniser.pad_token_id, int), (
            "Expected tokeniser.pad_token_id to be an integer, but got "
            f"{type(tokeniser.pad_token_id)}."
        )
        return (tokeniser.pad_token, tokeniser.pad_token_id)

    # If the tokeniser has a BOS token, use it as the padding token
    if tokeniser.bos_token is not None and tokeniser.bos_token_id is not None:
        assert isinstance(tokeniser.bos_token, str), (
            "Expected tokeniser.bos_token to be a string, but got "
            f"{type(tokeniser.bos_token)}."
        )
        assert isinstance(tokeniser.bos_token_id, int), (
            "Expected tokeniser.bos_token_id to be an integer, but got "
            f"{type(tokeniser.bos_token_id)}."
        )
        pad_token = tokeniser.bos_token
        pad_token_id = tokeniser.bos_token_id

    # If the tokeniser has an EOS token, use it as the padding token
    elif tokeniser.eos_token is not None and tokeniser.eos_token_id is not None:
        assert isinstance(tokeniser.eos_token, str), (
            "Expected tokeniser.eos_token to be a string, but got "
            f"{type(tokeniser.eos_token)}."
        )
        assert isinstance(tokeniser.eos_token_id, int), (
            "Expected tokeniser.eos_token_id to be an integer, but got "
            f"{type(tokeniser.eos_token_id)}."
        )
        pad_token = tokeniser.eos_token
        pad_token_id = tokeniser.eos_token_id

    # Otherwise, try to find a candidate padding token in the vocabulary
    else:
        for candidate in PAD_TOKENS:
            if candidate in tokeniser.get_vocab():
                pad_token = candidate
                pad_token_id = tokeniser.get_vocab()[candidate]
                break
        else:
            log_once(
                "Could not identify a padding token for the model. Please ensure that "
                "this has been set in the tokeniser's configuration. Using no padding "
                "token. This may lead to unexpected behavior in the model.",
                level=logging.WARNING,
            )
            return None, None

    log_once(
        f"Padding token was not set, but detected it as {pad_token!r} with ID "
        f"{pad_token_id}.",
        level=logging.DEBUG,
    )
    return pad_token, pad_token_id


def get_special_token_metadata(tokeniser: "PreTrainedTokenizerBase") -> dict:
    """Get the special token metadata for a tokeniser.

    Args:
        tokeniser:
            The tokeniser.

    Returns:
        The special token metadata.
    """
    # Create some test input IDs, to check if the tokeniser is adding special tokens
    test_input_ids = tokeniser("Test").input_ids

    # Extract the CLS token IDs from the tokeniser, if it's using them
    has_cls_token = True
    if tokeniser.cls_token_id in test_input_ids:
        cls_token_id = tokeniser.cls_token_id
        cls_token = tokeniser.cls_token
    elif tokeniser.bos_token_id in test_input_ids:
        cls_token_id = tokeniser.bos_token_id
        cls_token = tokeniser.bos_token
    elif tokeniser.cls_token is not None:
        cls_token_id = tokeniser.cls_token_id
        cls_token = tokeniser.cls_token
        has_cls_token = False
    else:
        cls_token_id = tokeniser.bos_token_id
        cls_token = tokeniser.bos_token
        has_cls_token = False

    # Extract the SEP token IDs from the tokeniser, if it's using them
    has_sep_token = True
    if tokeniser.sep_token_id in test_input_ids:
        sep_token = tokeniser.sep_token
    elif tokeniser.eos_token_id in test_input_ids:
        sep_token = tokeniser.eos_token
    elif tokeniser.sep_token is not None:
        sep_token = tokeniser.sep_token
        has_sep_token = False
    else:
        sep_token = tokeniser.eos_token
        has_sep_token = False

    return dict(
        cls_token_id=cls_token_id,
        cls_token=cls_token,
        sep_token=sep_token,
        has_cls_token=has_cls_token,
        has_sep_token=has_sep_token,
    )
