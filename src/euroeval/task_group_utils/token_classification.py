"""Utility functions related to the token-classification task group."""

import collections.abc as c
import json
import logging
import typing as t
from copy import deepcopy

import numpy as np
from transformers.trainer_utils import EvalPrediction

from ..exceptions import InvalidBenchmark
from ..logging_utils import log
from ..string_utils import extract_json_dict_from_string
from ..utils import raise_if_model_output_contains_nan_values

if t.TYPE_CHECKING:
    from datasets.arrow_dataset import Dataset
    from transformers.tokenization_utils import PreTrainedTokenizer
    from transformers.tokenization_utils_base import BatchEncoding

    from ..data_models import BenchmarkConfig, DatasetConfig, GenerativeModelOutput
    from ..types import Labels, Predictions


def compute_metrics(
    model_outputs_and_labels: "tuple[Predictions, Labels] | EvalPrediction",
    has_misc_tags: bool,
    dataset_config: "DatasetConfig",
    benchmark_config: "BenchmarkConfig",
    dataset: "Dataset",
) -> dict[str, float]:
    """Compute the metrics needed for evaluation.

    Args:
        model_outputs_and_labels:
            The first array contains the probability predictions and the second
            array contains the true labels.
        has_misc_tags:
            Whether the dataset has MISC tags.
        dataset_config:
            The configuration of the dataset.
        benchmark_config:
            The configuration of the benchmark.
        dataset:
            The dataset used for evaluation. This is only used in case any additional
            metadata is used to compute the metrics.

    Returns:
        A dictionary with the names of the metrics as keys and the metric values as
        values.
    """
    predictions, labels = _extract_predictions_and_labels(
        model_outputs_and_labels=model_outputs_and_labels, dataset_config=dataset_config
    )

    raise_if_model_output_contains_nan_values(model_output=predictions)

    # Replace predicted tag with either MISC or O tags if they are not part of the
    # dataset
    labels_without_misc = {
        label
        for label in dataset_config.id2label.values()
        if label not in {"b-misc", "i-misc"}
    }
    _replace_ner_tags_with_misc_or_o(
        predictions=predictions,
        has_misc_tags=has_misc_tags,
        labels_without_misc=labels_without_misc,
    )

    # Build no-misc variants only when needed by any metric
    needs_no_misc = any(
        m.name == "micro_f1_no_misc" for m in dataset_config.task.metrics
    )
    predictions_no_misc: list[list[str]] = []
    labels_no_misc: list[list[str]] = []
    if needs_no_misc:
        predictions_no_misc, labels_no_misc = _build_no_misc_variants(
            predictions=predictions, labels=labels
        )

    # Compute each metric defined on the task
    result: dict[str, float] = {}
    for metric in dataset_config.task.metrics:
        # Select the appropriate predictions/labels variant
        if metric.name == "micro_f1_no_misc":
            preds = predictions_no_misc
            refs = labels_no_misc
        else:
            preds = predictions
            refs = list(labels)

        result[metric.name] = _compute_single_metric(
            metric=metric,
            metric_name=metric.name,
            predictions=preds,
            labels=refs,
            dataset=dataset,
            dataset_config=dataset_config,
            benchmark_config=benchmark_config,
        )

    return result


def _build_no_misc_variants(
    predictions: list[list[str]], labels: list[list[str]]
) -> "tuple[list[list[str]], list[list[str]]]":
    """Build no-MISC variants of predictions and labels.

    Args:
        predictions:
            The predictions to process.
        labels:
            The labels to process.

    Returns:
        Tuple of (predictions_no_misc, labels_no_misc).
    """
    predictions_no_misc = deepcopy(predictions)
    for i, prediction_list in enumerate(predictions_no_misc):
        for j, ner_tag in enumerate(prediction_list):
            if ner_tag[-4:] == "misc":
                predictions_no_misc[i][j] = "o"

    labels_no_misc = deepcopy(labels)  # ty: ignore[invalid-assignment]
    for i, label_list in enumerate(labels_no_misc):
        for j, ner_tag in enumerate(label_list):
            if (
                isinstance(ner_tag, str)
                and len(ner_tag) >= 4
                and ner_tag[-4:] == "misc"
            ):
                labels_no_misc[i][j] = "o"

    return predictions_no_misc, labels_no_misc


def _compute_single_metric(
    metric: t.Callable,
    metric_name: str,
    predictions: list[list[str]],
    labels: list[list[str]],
    dataset: "Dataset",
    dataset_config: "DatasetConfig",
    benchmark_config: "BenchmarkConfig",
) -> float:
    """Compute a single metric value.

    Args:
        metric:
            The metric function to call.
        metric_name:
            The name of the metric.
        predictions:
            The predictions to evaluate.
        labels:
            The labels to evaluate.
        dataset:
            The dataset.
        dataset_config:
            The dataset configuration.
        benchmark_config:
            The benchmark configuration.

    Returns:
        The metric value.

    Raises:
        InvalidBenchmark:
            If the predictions and labels are not of the same length.
    """
    all_zero = all(
        all(tag == "o" for tag in pred_list) for pred_list in predictions
    ) and all(all(tag == "o" for tag in ref_list) for ref_list in labels)

    if all_zero:
        return 1.0

    score: float | None = metric(
        predictions=predictions,
        references=labels,
        dataset=dataset,
        dataset_config=dataset_config,
        benchmark_config=benchmark_config,
    )
    if score is None:
        raise InvalidBenchmark("The predictions and labels are not of the same length.")
    return score


def _extract_predictions_and_labels(
    model_outputs_and_labels: "tuple[Predictions, Labels] | EvalPrediction",
    dataset_config: "DatasetConfig",
) -> "tuple[list[list[str]], list[list[str]]]":
    """Extract predictions and labels from model outputs.

    Args:
        model_outputs_and_labels:
            The model outputs and labels tuple or EvalPrediction.
        dataset_config:
            The dataset configuration.

    Returns:
        Tuple of (predictions, labels) as lists of string lists.
    """
    model_outputs, labels = model_outputs_and_labels

    # If the model outputs is a pair, then the first element corresponds to the model
    # predictions
    if isinstance(model_outputs, tuple) and len(model_outputs) == 2:
        model_outputs = model_outputs[0]

    predictions: list[list[str]]

    if not isinstance(model_outputs[0][0], str):
        raw_predictions: list[list[int]] = np.argmax(model_outputs, axis=-1).tolist()

        # Remove ignored index (special tokens)
        predictions = [
            [
                dataset_config.id2label[pred_id]
                for pred_id, lbl_id in zip(pred, label)
                if lbl_id != -100
            ]
            for pred, label in zip(raw_predictions, labels)
        ]
        labels = [
            [
                (
                    dataset_config.id2label[int(lbl_id)]
                    if isinstance(lbl_id, int) or isinstance(lbl_id, np.int_)
                    else lbl_id
                )
                for lbl_id in label
                if lbl_id != -100
            ]
            for label in labels
        ]
    else:
        predictions = list(model_outputs)  # ty: ignore[invalid-assignment]

    return predictions, labels  # ty: ignore[invalid-assignment,invalid-return-type]


def _replace_ner_tags_with_misc_or_o(
    predictions: list[list[str]], has_misc_tags: bool, labels_without_misc: set[str]
) -> None:
    """Replace predicted tags with MISC or O based on dataset tags.

    Modifies predictions in-place.

    Args:
        predictions:
            The predictions to modify.
        has_misc_tags:
            Whether the dataset has MISC tags.
        labels_without_misc:
            Set of valid NER tags excluding MISC.
    """
    for i, prediction_list in enumerate(predictions):
        for j, ner_tag in enumerate(prediction_list):
            if ner_tag not in labels_without_misc:
                if has_misc_tags and ner_tag[:2] == "b-":
                    predictions[i][j] = "b-misc"
                elif has_misc_tags and ner_tag[:2] == "i-":
                    predictions[i][j] = "i-misc"
                else:
                    predictions[i][j] = "o"


def extract_labels_from_generation(
    input_batch: dict[str, list],
    model_output: "GenerativeModelOutput",
    dataset_config: "DatasetConfig",
) -> c.Sequence[t.Any]:
    """Extract the predicted labels from the generated output.

    Entity text matches complete contiguous token sequences exactly. Candidate
    spans across entity types are accepted longest-first, with stable input order
    for equal-length overlaps. Repeated occurrences are considered left to right;
    repeated surfaces cannot always be disambiguated by the generated entity-list
    schema.

    Args:
        input_batch:
            The input batch, where the keys are the feature names and the values
            are lists with the feature values.
        model_output:
            The raw generated output of the model.
        dataset_config:
            The configuration of the dataset.

    Returns:
        The predicted labels.
    """
    tokens = input_batch["tokens"]
    predicted_labels: list[list[str]] = [["o"] * len(token_ids) for token_ids in tokens]
    for idx, raw_prediction in enumerate(model_output.sequences):
        prediction_dict = extract_json_dict_from_string(s=raw_prediction)
        if prediction_dict is None:
            model_output.failed_instances.append(
                dict(sample_index=idx, error="Could not parse JSON from model output")
            )
            continue

        prompt_label_mapping = dataset_config.prompt_label_mapping
        candidates: list[tuple[int, int, str]] = []
        token_sequence = tokens[idx]
        for prompt_tag_name, named_entities in prediction_dict.items():
            if not isinstance(named_entities, list):
                log(
                    "The model produced an invalid format for the named entities. "
                    f"Expected a list but got {type(named_entities)}. Skipping.",
                    level=logging.DEBUG,
                )
                continue
            try:
                named_entities = [str(ne) for ne in named_entities]
            except Exception:
                log(
                    "The model produced an invalid format for the named entities. "
                    f"Expected a list of strings but got {named_entities}. Skipping.",
                    level=logging.DEBUG,
                )
                continue
            try:
                tag_name = [
                    tag[2:]
                    for tag, prompt_tag in prompt_label_mapping.items()
                    if prompt_tag == prompt_tag_name
                ][0]
            except IndexError:
                log(
                    "The model produced an invalid prompt tag name, "
                    f"{prompt_tag_name}. Skipping.",
                    level=logging.DEBUG,
                )
                continue

            for named_entity in named_entities:
                entity_tokens = str(named_entity).split()
                span_length = len(entity_tokens)
                if not span_length:
                    continue
                for start_idx in range(len(token_sequence) - span_length + 1):
                    end_idx = start_idx + span_length
                    if list(token_sequence[start_idx:end_idx]) == entity_tokens:
                        candidates.append((span_length, start_idx, tag_name))

        for span_length, start_idx, candidate_tag in sorted(
            candidates, key=lambda candidate: -candidate[0]
        ):
            end_idx = start_idx + span_length
            if any(label != "o" for label in predicted_labels[idx][start_idx:end_idx]):
                continue
            predicted_labels[idx][start_idx] = f"b-{candidate_tag}"
            predicted_labels[idx][start_idx + 1 : end_idx] = [f"i-{candidate_tag}"] * (
                span_length - 1
            )
    return predicted_labels


def serialise_ner_tags(
    tokens: c.Sequence[str],
    labels: c.Sequence[str | int],
    prompt_label_mapping: dict[str, str],
) -> str:
    """Serialise NER token tags into the JSON answer string used as the gold answer.

    This is the canonical serialisation for token-classification answers: it is used
    both to construct the few-shot demonstration answers and the gold answer that BPC
    scoring measures, so the two never diverge.

    Args:
        tokens:
            The tokens of the example.
        labels:
            The BIO tags aligned with `tokens` (e.g. ``"b-per"``, ``"i-per"``, ``"o"``).
        prompt_label_mapping:
            Mapping from lower-cased BIO tag to the localised prompt label.

    Returns:
        A JSON object string mapping each localised prompt label to the list of tagged
        entity strings, with every label type present (empty lists included).
    """
    tagged: dict[str, list[str]] = {
        prompt_label: list() for prompt_label in prompt_label_mapping.values()
    }
    for token, label in zip(tokens, labels):
        label_str = str(label).lower()
        if label_str == "o" or label_str not in prompt_label_mapping:
            continue
        prompt_label = prompt_label_mapping[label_str]
        if label_str.startswith("b-"):
            tagged[prompt_label].append(token)
        elif label_str.startswith("i-") and tagged[prompt_label]:
            tagged[prompt_label][-1] += " " + token
    return json.dumps(tagged, ensure_ascii=False)


def serialised_ner_content_length(serialised_tags: str) -> int:
    """Count the entity-text characters in a serialised NER answer.

    The serialised answer (see `serialise_ner_tags`) is a JSON object whose every label
    key is always present, so the bulk of its characters are fixed scaffolding (keys,
    braces, brackets, commas) that a model predicts near-perfectly after seeing the
    same format in the few-shot demonstrations. Dividing BPC by the full string length
    therefore drowns the entity signal in predictable boilerplate. This returns just
    the number of characters belonging to the tagged entity strings, so BPC can be
    measured per entity character instead.

    Args:
        serialised_tags:
            A serialised NER answer as produced by `serialise_ner_tags`.

    Returns:
        The total number of characters across all tagged entity strings (0 if the
        example has no entities).
    """
    tagged: dict[str, list[str]] = json.loads(serialised_tags)
    return sum(len(entity) for entities in tagged.values() for entity in entities)


def tokenize_and_align_labels(
    examples: dict,
    tokeniser: "PreTrainedTokenizer",
    label2id: dict[str, int],
    padding: bool = False,
) -> "BatchEncoding":
    """Tokenise all texts and align the labels with them.

    Args:
        examples:
            The examples to be tokenised.
        tokeniser:
            A pretrained tokeniser.
        label2id:
            A dictionary that converts NER tags to IDs.
        padding (optional):
            Whether to statically pad within the mapping chunk. Defaults to False so
            the data collator pads dynamically per batch for attention-mask-aware
            models.

    Returns:
        A dictionary containing the tokenized data as well as labels.

    Raises:
        InvalidBenchmark:
            If the tokeniser is not of a "fast" variant and the word IDs cannot be
            extracted, or if a label was not found in the model's config.
    """
    # Tokenise the texts. We use the `is_split_into_words` argument here because
    # the texts in our dataset are lists of words (with a label for each word).
    tokenized_inputs = tokeniser(
        examples["tokens"], is_split_into_words=True, truncation=True, padding=padding
    )

    # Extract a mapping between all the tokens and their corresponding word. If the
    # tokeniser is of a "fast" variant then this can be accessed through the
    # `word_ids` method. Otherwise, we have to extract it manually.
    all_labels: list[list[int]] = list()
    labels: list[str]
    word_ids: list[int | None]
    for i, labels in enumerate(examples["labels"]):
        # Try to get the word IDs from the tokeniser
        try:
            word_ids = tokenized_inputs.word_ids(batch_index=i)

        # If the tokeniser is not of a "fast" variant, we have to extract the word
        # IDs manually
        except ValueError:
            # Get the list of words in the document
            words: list[str] = examples["tokens"][i]

            # Get the list of token IDs in the document
            tok_ids: list[int] = tokenized_inputs.input_ids[i]

            # Decode the token IDs
            tokens = tokeniser.convert_ids_to_tokens(tok_ids)
            assert isinstance(tokens, list)
            tokens = t.cast(list[str], tokens)

            # Remove prefixes from the tokens
            prefixes_to_remove = ["▁", "##"]
            for tok_idx, tok in enumerate(tokens):
                if tok:
                    for prefix in prefixes_to_remove:
                        if tok.startswith(prefix):
                            tokens[tok_idx] = tok[len(prefix) :]

            # Replace UNK tokens with the correct word
            tokens = handle_unk_tokens(tokeniser=tokeniser, tokens=tokens, words=words)

            # Get list of special tokens. Some tokenisers do not record these
            # properly, which is why we convert the values to their indices and
            # then back to strings
            sp_toks = [
                tokeniser.convert_ids_to_tokens(tokeniser.convert_tokens_to_ids(sp_tok))
                for sp_tok in tokeniser.special_tokens_map.values()
            ]

            # Replace special tokens with `None`
            tokens_with_none = [None if tok in sp_toks else tok for tok in tokens]

            # Get the alignment between the words and the tokens, on a character
            # level
            word_idxs = [
                word_idx for word_idx, word in enumerate(words) for _ in str(word)
            ]
            token_idxs = [
                tok_idx
                for tok_idx, tok_or_none in enumerate(tokens_with_none)
                for _ in str(tok_or_none)
                if tok_or_none is not None
            ]
            alignment = list(zip(word_idxs, token_idxs))

            # Raise error if there are not as many characters in the words as in
            # the tokens. This can be due to the use of a different prefix.
            if len(word_idxs) != len(token_idxs):
                raise InvalidBenchmark(
                    "The tokens could not be aligned with the words during manual "
                    "word-token alignment. It seems that the tokeniser is neither "
                    "of the fast variant nor of a SentencePiece/WordPiece variant."
                )

            # Get the aligned word IDs
            word_ids = list()
            for tok_idx, tok_or_none in enumerate(tokens_with_none):
                if tok_or_none is None or tok_or_none == "":
                    word_ids.append(None)
                else:
                    word_idx = [
                        word_idx
                        for word_idx, token_idx in alignment
                        if token_idx == tok_idx
                    ][0]
                    word_ids.append(word_idx)

        previous_word_idx: int | None = None
        label_ids: list[int] = list()
        for word_id in word_ids:
            # Special tokens have a word id that is None. We set the label to -100
            # so they are automatically ignored in the loss function
            if word_id is None:
                label_ids.append(-100)

            # We set the label for the first token of each word
            elif word_id != previous_word_idx:
                label = labels[word_id]
                try:
                    label_id = label2id[label.lower()]
                except KeyError as e:
                    msg = f"The label {label} was not found in the model's config."
                    raise InvalidBenchmark(msg) from e
                label_ids.append(label_id)

            # For the other tokens in a word, we set the label to -100
            else:
                label_ids.append(-100)

            previous_word_idx = word_id

        all_labels.append(label_ids)
    tokenized_inputs["labels"] = all_labels
    return tokenized_inputs


def handle_unk_tokens(
    tokeniser: "PreTrainedTokenizer", tokens: list[str], words: c.Sequence[str]
) -> c.Sequence[str]:
    """Replace unknown tokens in the tokens with the corresponding word.

    Args:
        tokeniser:
            The tokeniser used to tokenise the words.
        tokens:
            The list of tokens.
        words:
            The list of words.

    Returns:
        The list of tokens with unknown tokens replaced by the corresponding word.
    """
    # Locate the token indices of the unknown tokens
    token_unk_idxs = [i for i, tok in enumerate(tokens) if tok == tokeniser.unk_token]

    # Locate the word indices of the words which contain an unknown token
    word_unk_idxs = [
        i
        for i, word in enumerate(words)
        if tokeniser.unk_token
        in tokeniser.convert_ids_to_tokens(
            tokeniser.encode(word, add_special_tokens=False)
        )
    ]

    # Iterate over the token index and word index pairs
    for tok_idx, word_idx in zip(token_unk_idxs, word_unk_idxs):
        # Fetch the word
        word = words[word_idx]

        # Tokenise the word, which is now a list containing at least one UNK token
        tokens_with_unk = tokeniser.convert_ids_to_tokens(
            tokeniser.encode(word, add_special_tokens=False)
        )

        # Iterate over the tokens in the word
        for possible_unk_token in tokens_with_unk:
            # If the token is not an UNK token then we remove the first occurence
            # of the content of this token from the word. The result of the `word`
            # variable will be the content of the UNK token.
            # NOTE: This is a bit hacky and not bulletproof. For instance, if the
            # word is "1925-1950" and the tokeniser splits it into ["[UNK]", "-",
            # "19", "50"], then the result will be 2519 instead of 1925. This
            # happens almost never, however, so we can live with it.
            if possible_unk_token != tokeniser.unk_token:
                word = word.replace(possible_unk_token, "", 1)

        # Replace the token with the word
        tokens[tok_idx] = word

    return tokens
