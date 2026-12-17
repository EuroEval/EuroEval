"""Utility functions related to the question-answering task group."""

import collections.abc as c
import logging
import typing as t
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from transformers.modeling_outputs import ModelOutput
from transformers.tokenization_utils_base import (
    PreTrainedTokenizerBase,
    TruncationStrategy,
)
from transformers.trainer import Trainer
from transformers.trainer_utils import EvalPrediction

from ..exceptions import InvalidBenchmark
from ..logging_utils import log_once
from ..tokenisation_utils import get_special_token_metadata
from ..types import Predictions
from ._common import compute_simple_metrics, normalise_model_outputs

if t.TYPE_CHECKING:
    import torch.nn as nn
    from datasets.arrow_dataset import Dataset
    from transformers.modeling_utils import PreTrainedModel
    from transformers.tokenization_utils import PreTrainedTokenizer
    from transformers.tokenization_utils_base import BatchEncoding
    from transformers.trainer_callback import TrainerCallback
    from transformers.training_args import TrainingArguments

    from ..data_models import BenchmarkConfig, DatasetConfig, GenerativeModelOutput
    from ..types import Labels


class QuestionAnsweringTrainer(Trainer):
    """Trainer subclass for question answering tasks."""

    def __init__(
        self,
        model: "PreTrainedModel | nn.Module",
        processing_class: "PreTrainedTokenizerBase",
        args: "TrainingArguments",
        train_dataset: "Dataset",
        eval_dataset: "Dataset",
        compute_metrics: "c.Callable[[EvalPrediction], dict[str, float]]",
        callbacks: "list[TrainerCallback]",
        data_collator: "c.Callable",
        **kwargs,
    ) -> None:
        """Initialise the trainer.

        Args:
            model: The model to train or evaluate.
            processing_class: Tokenizer used to process inputs.
            args: Training and evaluation configuration.
            train_dataset: Prepared training examples.
            eval_dataset: Prepared evaluation examples.
            compute_metrics: Function that computes evaluation metrics.
            callbacks: Trainer callbacks.
            data_collator: Function that collates examples into batches.
            **kwargs: Additional arguments passed to the base trainer.
        """
        super().__init__(
            model=model,
            processing_class=processing_class,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            compute_metrics=compute_metrics,
            callbacks=callbacks,
            data_collator=data_collator,
            **kwargs,
        )

        # Get the CLS token id for the processing_class
        if self.processing_class is not None:
            assert isinstance(self.processing_class, PreTrainedTokenizerBase)
            special_token_metadata = get_special_token_metadata(self.processing_class)
            self.cls_token_id = special_token_metadata["cls_token_id"]

        # Set the label names
        self.label_names = ["start_positions", "end_positions"]

        # `compute_loss` computes per-batch mean QA cross-entropy without using
        # `num_items_in_batch`, so `Trainer.training_step` must scale by
        # `current_gradient_accumulation_steps`.
        self.model_accepts_loss_kwargs = False

    def compute_loss(
        self,
        model: "nn.Module",
        inputs: dict[str, torch.Tensor | t.Any],
        return_outputs: bool = False,
        num_items_in_batch: torch.Tensor | int | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, t.Any]:
        """Compute padding-invariant question answering loss.

        Masks padding positions (``attention_mask == 0``) to ``-inf`` before computing
        start/end cross-entropy in ``float32`` so padding tokens cannot contribute to
        the softmax denominator or parameter gradients. Delegates to the base
        ``Trainer.compute_loss`` when ``attention_mask``, ``start_positions``, or
        ``end_positions`` are absent.

        Args:
            model:
                The question-answering model to evaluate.
            inputs:
                Mapping of input tensors for the current batch. Not mutated in place.
            return_outputs (optional):
                Whether to return ``(loss, outputs)`` instead of only ``loss``.
                Defaults to False.
            num_items_in_batch (optional):
                Batch item count passed by ``Trainer``; forwarded only when delegating
                to ``super().compute_loss``. Defaults to None.

        Returns:
            The scalar loss tensor, or ``(loss, outputs)`` when ``return_outputs`` is
            True with ``outputs`` carrying the computed loss and padding-masked
            ``start_logits`` and ``end_logits``.
        """
        attention_mask = inputs.get("attention_mask")
        start_positions = inputs.get("start_positions")
        end_positions = inputs.get("end_positions")
        if attention_mask is None or start_positions is None or end_positions is None:
            return super().compute_loss(
                model=model,
                inputs=inputs,
                return_outputs=return_outputs,
                num_items_in_batch=num_items_in_batch,
            )

        model_inputs = {
            key: value
            for key, value in inputs.items()
            if key not in {"start_positions", "end_positions"}
        }
        outputs = model(**model_inputs)

        if isinstance(outputs, dict):
            start_logits = outputs["start_logits"]
            end_logits = outputs["end_logits"]
        else:
            start_logits = outputs[0]
            end_logits = outputs[1]

        pad_mask = attention_mask == 0
        masked_start_logits = start_logits.masked_fill(
            mask=pad_mask, value=float("-inf")
        )
        masked_end_logits = end_logits.masked_fill(mask=pad_mask, value=float("-inf"))

        if start_positions.ndim > 1:
            start_positions = start_positions.squeeze(-1)
        if end_positions.ndim > 1:
            end_positions = end_positions.squeeze(-1)

        ignored_index = masked_start_logits.size(1)
        start_positions = start_positions.clamp(min=0, max=ignored_index)
        end_positions = end_positions.clamp(min=0, max=ignored_index)

        start_loss = F.cross_entropy(
            input=masked_start_logits.float(),
            target=start_positions,
            ignore_index=ignored_index,
        )
        end_loss = F.cross_entropy(
            input=masked_end_logits.float(),
            target=end_positions,
            ignore_index=ignored_index,
        )
        loss = (start_loss + end_loss) / 2

        if return_outputs:
            if isinstance(outputs, dict):
                updated_outputs: dict[str, t.Any] = {
                    "loss": loss,
                    "start_logits": masked_start_logits,
                    "end_logits": masked_end_logits,
                }
                for key, value in outputs.items():
                    if key not in updated_outputs:
                        updated_outputs[key] = value
                if isinstance(outputs, ModelOutput):
                    outputs = type(outputs)(**updated_outputs)
                else:
                    outputs = updated_outputs
            else:
                outputs = (loss, masked_start_logits, masked_end_logits, *outputs[2:])
            return loss, outputs

        return loss

    def evaluate(  # ty: ignore[invalid-method-override]
        self,
        eval_dataset: "Dataset | dict[str, Dataset] | None" = None,
        ignore_keys: list[str] | None = None,
        metric_key_prefix: str = "eval",
        orig_eval_dataset: "Dataset | None" = None,
    ) -> dict[str, float]:
        """Evaluate the model on the given dataset.

        Args:
            eval_dataset (optional):
                The dataset to evaluate on. If None, then use the stored evaluation
                dataset.
            orig_eval_dataset (optional):
                The original evaluation dataset, before any postprocessing. If None,
                then use the stored original evaluation dataset.
            ignore_keys (optional):
                The keys to ignore when computing the metrics.
            metric_key_prefix (optional):
                The prefix to use for the metric keys.

        Returns:
            The metrics computed on the evaluation dataset.
        """
        eval_dataloader = self.get_eval_dataloader(
            eval_dataset if eval_dataset is not None else None  # ty: ignore[invalid-argument-type]
        )

        # Temporarily disable metric computation, we will do it in the loop here.
        compute_metrics = self.compute_metrics
        self.compute_metrics = None
        need_predictions = orig_eval_dataset is not None and eval_dataset is not None
        try:
            output = self.evaluation_loop(
                eval_dataloader,
                description="Evaluation",
                prediction_loss_only=(
                    True if (compute_metrics is None or not need_predictions) else None
                ),
                ignore_keys=ignore_keys,
                metric_key_prefix=metric_key_prefix,
            )
        finally:
            self.compute_metrics = compute_metrics

        metrics = output.metrics
        assert metrics is not None

        if need_predictions:
            predictions = output.predictions
            assert isinstance(predictions, tuple)
            assert orig_eval_dataset is not None
            preds_and_labels = postprocess_predictions_and_labels(
                predictions=t.cast("tuple[np.ndarray, ...]", predictions),
                dataset=orig_eval_dataset,
                prepared_dataset=t.cast("Dataset", eval_dataset),
                cls_token_index=self.cls_token_id,
            )
            assert self.compute_metrics is not None

            new_metrics = self.compute_metrics(EvalPrediction(*preds_and_labels))  # ty: ignore[invalid-argument-type]
            metrics.update(new_metrics)

            # Prefix all keys with metric_key_prefix + '_'
            for key in list(metrics.keys()):
                if not key.startswith(f"{metric_key_prefix}_"):
                    metrics[f"{metric_key_prefix}_{key}"] = metrics.pop(key)

        # Only the main node log the results by default
        if self.args.should_log:
            self.log(metrics)

        self.control = self.callback_handler.on_evaluate(
            args=self.args, state=self.state, control=self.control, metrics=metrics
        )
        return metrics


def compute_metrics(
    model_outputs_and_labels: "tuple[Predictions, Labels] | EvalPrediction",
    dataset_config: "DatasetConfig",
    benchmark_config: "BenchmarkConfig",
    dataset: "Dataset",
) -> dict[str, float]:
    """Compute the metrics needed for evaluation.

    Args:
        model_outputs_and_labels:
            The first sequence contains the model outputs and the second sequence
            contains the true labels.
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
    _, labels, predictions = normalise_model_outputs(
        model_outputs_and_labels=model_outputs_and_labels
    )

    return compute_simple_metrics(
        predictions=predictions,
        references=labels,
        dataset=dataset,
        dataset_config=dataset_config,
        benchmark_config=benchmark_config,
    )


def postprocess_predictions_and_labels(
    predictions: tuple[np.ndarray, ...],
    dataset: "Dataset",
    prepared_dataset: "Dataset",
    cls_token_index: int,
) -> tuple[c.Sequence[dict], c.Sequence[dict]]:
    """Postprocess the predictions and labels, to allow easier metric computation.

    Args:
        predictions:
            A tuple whose first two elements are (start_logits, end_logits).
        dataset:
            The dataset containing the examples.
        prepared_dataset:
            The dataset containing the prepared examples.
        cls_token_index:
            The index of the CLS token.

    Returns:
        The postprocessed predictions and labels.

    Raises:
        InvalidBenchmark:
            If the predictions are not a tuple with the first two elements being
            (start_logits, end_logits).
    """
    if len(predictions) < 2:
        raise InvalidBenchmark(
            "The predictions should be a tuple with the first two elements being "
            "(start_logits, end_logits), but got {len(predictions)} elements instead: "
            f"{predictions}."
        )

    all_start_logits, all_end_logits = predictions[:2]

    # Build a map from an example to its corresponding features, being the blocks of
    # text from the context that we're feeding into the model. An example can have
    # multiple features/blocks if it has a long context.
    id_to_index = {k: i for i, k in enumerate(dataset["id"])}
    features_per_example = defaultdict(list)
    for i, feature in enumerate(prepared_dataset):
        assert isinstance(feature, dict), (
            "Each feature in the prepared dataset should be a dictionary, "
            f"but got {type(feature)} instead."
        )
        id = feature["id"]
        example_index = id_to_index[id]
        features_per_example[example_index].append(i)

    # Loop over all the examples
    prediction_list: list[dict[str, t.Any]] = list()
    labels = list()
    for example_index, example in enumerate(dataset):
        assert isinstance(example, dict), (
            "Each example in the dataset should be a dictionary, but got "
            f"{type(example)} instead."
        )
        context = example["context"]
        assert isinstance(context, str), (
            f"Each example's context should be a string, but got {type(context)} "
            "instead."
        )

        # Extract the best valid answer associated with the current example
        best_answer = find_best_answer(
            all_start_logits=all_start_logits,
            all_end_logits=all_end_logits,
            prepared_dataset=prepared_dataset,
            feature_indices=features_per_example[example_index],
            context=context,
            max_answer_length=30,
            num_best_logits=20,
            min_null_score=0.0,
            cls_token_index=cls_token_index,
        )

        # Create the final prediction dictionary, to be added to the list of
        # predictions
        prediction = dict(
            id=example["id"], prediction_text=best_answer, no_answer_probability=0.0
        )

        # Add the answer to the list of predictions
        prediction_list.append(prediction)

        # Create the associated reference dictionary, to be added to the list of
        # references
        label = dict(
            id=example["id"],
            answers=dict(
                text=example["answers"]["text"],
                answer_start=example["answers"]["answer_start"],
            ),
        )

        # Add the answer and label to the list of predictions and labels, respectively
        labels.append(label)

    return prediction_list, labels


def find_best_answer(
    all_start_logits: np.ndarray,
    all_end_logits: np.ndarray,
    prepared_dataset: "Dataset",
    feature_indices: c.Sequence[int],
    context: str,
    max_answer_length: int,
    num_best_logits: int,
    min_null_score: float,
    cls_token_index: int,
) -> str:
    """Find the best answer for a given example.

    Args:
        all_start_logits:
            The start logits for all the features.
        all_end_logits:
            The end logits for all the features.
        prepared_dataset:
            The dataset containing the prepared examples.
        feature_indices:
            The indices of the features associated with the current example.
        context:
            The context of the example.
        max_answer_length:
            The maximum length of the answer.
        num_best_logits:
            The number of best logits to consider.
        min_null_score:
            The minimum score an answer can have.
        cls_token_index:
            The index of the CLS token.

    Returns:
        The best answer for the example.
    """
    # Loop through all the features associated to the current example
    valid_answers: list[dict] = list()
    for feature_index in feature_indices:
        # Get the features associated with the current example
        features = prepared_dataset[feature_index]

        # Get the predictions of the model for this feature
        start_logits = all_start_logits[feature_index]
        end_logits = all_end_logits[feature_index]

        # Update minimum null prediction
        cls_index = features["input_ids"].index(cls_token_index)
        feature_null_score = (start_logits[cls_index] + end_logits[cls_index]).item()
        if min_null_score < feature_null_score:
            min_null_score = feature_null_score

        # Find the valid answers for the feature
        valid_answers_for_feature = find_valid_answers(
            start_logits=start_logits,
            end_logits=end_logits,
            offset_mapping=features["offset_mapping"],
            context=context,
            max_answer_length=max_answer_length,
            num_best_logits=num_best_logits,
            min_null_score=min_null_score,
            attention_mask=features.get("attention_mask"),
        )
        valid_answers.extend(valid_answers_for_feature)

    # In the very rare edge case we have not a single non-null prediction, we create a
    # fake prediction to avoid failure
    if not valid_answers:
        return ""

    # Otherwise, we select the answer with the largest score as the best answer, and
    # return it
    best_answer_dict = sorted(valid_answers, key=lambda x: x["score"], reverse=True)[0]
    return best_answer_dict["text"]


def find_valid_answers(
    start_logits: np.ndarray,
    end_logits: np.ndarray,
    offset_mapping: c.Sequence[tuple[int, int]],
    context: str,
    max_answer_length: int,
    num_best_logits: int,
    min_null_score: float,
    attention_mask: c.Sequence[int] | None = None,
) -> c.Sequence[dict]:
    """Find the valid answers from the start and end indexes.

    Args:
        start_logits:
            The logits for the start of the answer.
        end_logits:
            The logits for the end of the answer.
        offset_mapping:
            The offset mapping, being a list of pairs of integers for each token index,
            containing the start and end character index in the original context.
        context:
            The context of the example.
        max_answer_length:
            The maximum length of the answer.
        num_best_logits:
            The number of best logits to consider. Note that this function will run in
            O(`num_best_logits` ^ 2) time.
        min_null_score:
            The minimum score an answer can have.
        attention_mask (optional):
            Attention mask aligned with the feature's tokens. Positions with value 0
            (and any logits beyond ``len(offset_mapping)``) are masked to ``-inf``
            before selecting the top ``num_best_logits`` candidates. Defaults to None.

    Returns:
        A list of the valid answers, each being a dictionary with keys "text" and
        "score", the score being the sum of the start and end logits.
    """
    feature_length = len(offset_mapping)
    masked_start_logits = _mask_qa_logits_array(
        logits=start_logits,
        feature_length=feature_length,
        attention_mask=attention_mask,
    )
    masked_end_logits = _mask_qa_logits_array(
        logits=end_logits, feature_length=feature_length, attention_mask=attention_mask
    )

    # Fetch the top-k predictions for the start- and end token indices, excluding any
    # masked (-inf) padding positions.
    start_indexes = [
        index
        for index in np.argsort(masked_start_logits)[
            -1 : -num_best_logits - 1 : -1
        ].tolist()
        if not np.isneginf(masked_start_logits[index])
    ]
    end_indexes = [
        index
        for index in np.argsort(masked_end_logits)[
            -1 : -num_best_logits - 1 : -1
        ].tolist()
        if not np.isneginf(masked_end_logits[index])
    ]

    # We loop over all combinations of starting and ending indexes for valid answers
    valid_answers = list()
    for start_index in start_indexes:
        for end_index in end_indexes:
            # If the starting or ending index is out-of-scope, meaning that they are
            # either out of bounds or correspond to part of the input_ids that are not
            # in the context, then we skip this index
            if (
                start_index >= len(offset_mapping)
                or end_index >= len(offset_mapping)
                or tuple(offset_mapping[start_index]) == (-1, -1)
                or tuple(offset_mapping[end_index]) == (-1, -1)
            ):
                continue

            # Do not consider answers with a length that is either negative or greater
            # than the context length
            max_val = max_answer_length + start_index - 1
            if end_index < start_index or end_index > max_val:
                continue

            # If we got to this point then the answer is valid, so we store the
            # corresponding start- and end character indices in the original context,
            # and from these extract the answer
            text = _answer_text_from_offsets(
                offset_mapping=offset_mapping,
                start_index=start_index,
                end_index=end_index,
                context=context,
            )

            # Compute the score of the answer, being the sum of the start and end
            # logits. Intuitively, this indicates how likely the answer is to be
            # correct, and allows us to pick the best valid answer.
            score = masked_start_logits[start_index] + masked_end_logits[end_index]

            # Add the answer to the list of valid answers, if the score is greater
            # than the minimum null score
            if score > min_null_score:
                valid_answers.append(dict(score=score, text=text))

    return valid_answers


def _answer_text_from_offsets(
    offset_mapping: c.Sequence[tuple[int, int]],
    start_index: int,
    end_index: int,
    context: str,
) -> str:
    """Slice the context for a predicted token span, repairing word-initial offsets.

    Some tokenisers (notably RobBERT-family models whose pre-tokeniser is
    ``Sequence[Whitespace, ByteLevel, Punctuation]`` rather than plain ByteLevel)
    report the start offset of a word-initial token one character into the word.
    Slicing the context with those offsets drops the first letter and collapses
    SQuAD Exact Match; see https://github.com/EuroEval/EuroEval/issues/2171.

    Only a hole that is not already covered by the previous in-context token is
    filled, and only across non-whitespace, so standard BERT/RoBERTa offsets and
    mid-word overflowing features are left alone.

    Args:
        offset_mapping:
            Character offsets for every token in the encoded feature.
        start_index:
            Index of the first token in the predicted answer span.
        end_index:
            Index of the final token in the predicted answer span.
        context:
            Original context from which to extract the answer text.

    Returns:
        The context slice for the predicted token span.
    """
    start_char = offset_mapping[start_index][0]
    end_char = offset_mapping[end_index][1]
    if (
        start_char > 0
        and start_char <= len(context)
        and not context[start_char - 1].isspace()
    ):
        prev = tuple(offset_mapping[start_index - 1]) if start_index > 0 else (-1, -1)
        if prev != (-1, -1):
            if prev[1] < start_char:
                while (
                    start_char > prev[1]
                    and start_char > 0
                    and not context[start_char - 1].isspace()
                ):
                    start_char -= 1
        elif start_char == 1 or context[start_char - 2].isspace():
            start_char -= 1
    return context[start_char:end_char]


def _mask_qa_logits_array(
    logits: np.ndarray, feature_length: int, attention_mask: c.Sequence[int] | None
) -> np.ndarray:
    """Return a copy of QA logits with padding and right-padded tail masked to ``-inf``.

    Args:
        logits:
            One-dimensional array of start or end logits for a single feature.
        feature_length:
            Number of tokens belonging to the unpadded/original feature
            (``len(offset_mapping)``).
        attention_mask:
            Optional attention mask aligned with the feature's tokens.

    Returns:
        A floating-point copy of ``logits`` with all positions at index
        ``>= feature_length`` and any position where ``attention_mask == 0`` (or
        beyond ``len(attention_mask)``) set to ``-np.inf``.
    """
    logits_array = np.asarray(logits)
    float_dtype = (
        logits_array.dtype
        if np.issubdtype(logits_array.dtype, np.floating)
        else np.float32
    )
    masked = np.array(logits_array, dtype=float_dtype, copy=True)
    masked[feature_length:] = -np.inf
    if attention_mask is not None:
        mask_array = np.asarray(attention_mask)
        valid_len = min(len(masked), len(mask_array))
        masked[:valid_len][mask_array[:valid_len] == 0] = -np.inf
        masked[valid_len:] = -np.inf
    return masked


def extract_labels_from_generation(
    input_batch: dict[str, list], model_output: "GenerativeModelOutput"
) -> c.Sequence[t.Any]:
    """Extract the predicted labels from the generated output.

    Args:
        input_batch:
            The input batch, where the keys are the feature names and the values
            are lists with the feature values.
        model_output:
            The raw generated output of the model.

    Returns:
        The predicted labels.
    """
    raw_predictions = model_output.sequences
    predictions = [
        dict(id=id, prediction_text=predicted_answer.lower(), no_answer_probability=0.0)
        for id, predicted_answer in zip(input_batch["id"], raw_predictions)
    ]
    return predictions


def prepare_test_examples(
    examples: "BatchEncoding",
    tokeniser: "PreTrainedTokenizer",
    padding: bool | str = "max_length",
) -> "BatchEncoding":
    """Prepare test examples.

    Args:
        examples:
            Dictionary of test examples.
        tokeniser:
            The tokeniser used to preprocess the examples.
        padding (optional):
            Padding strategy passed to the tokeniser. Defaults to ``"max_length"``.

    Returns:
        The prepared test examples.
    """
    # Some of the questions have lots of whitespace on the left, which is not useful
    # and will make the truncation of the context fail (the tokenised question will
    # take a lots of space). So we remove that left whitespace

    examples["question"] = [q.lstrip() for q in examples["question"]]

    # Extract special token metadata from the tokeniser
    special_token_metadata = get_special_token_metadata(tokeniser=tokeniser)
    has_cls_token = special_token_metadata["has_cls_token"]
    has_sep_token = special_token_metadata["has_sep_token"]
    cls_token = special_token_metadata["cls_token"]
    sep_token = special_token_metadata["sep_token"]

    # If the tokeniser is not adding special tokens, then we add them manually
    if not has_cls_token and not has_sep_token:
        examples["question"] = [
            f"{cls_token}{q}{sep_token}" for q in examples["question"]
        ]

        examples["context"] = [f"{c}{sep_token}" for c in examples["context"]]

    # Set the stride used during tokenisation, when the context is long enough to be
    # split into several features. Since we are always keeping the question tokens, we
    # need to make sure that the stride does not exceed the resulting maximum context
    # length.
    max_question_tokens = max(len(tokeniser(q).input_ids) for q in examples["question"])
    num_special_tokens = int(has_cls_token) + int(has_sep_token)
    stride = tokeniser.model_max_length // 4
    stride = min(
        stride,
        tokeniser.model_max_length - stride - max_question_tokens - num_special_tokens,
    )
    stride = max(stride, 0)
    max_length = tokeniser.model_max_length - stride
    max_length = max(max_length, 0)

    # Tokenise our examples with truncation and maybe padding, but keep the overflows
    # using a stride. This results in one example possible giving several features when
    # a context is long, each of those features having a context that overlaps a bit
    # the context of the previous feature.
    tokenised_examples = tokeniser(
        text=examples["question"],
        text_pair=examples["context"],
        truncation=TruncationStrategy.LONGEST_FIRST,
        max_length=max_length,
        stride=stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding=padding,
    )

    # Since one example might give us several features if it has a long context, we
    # need a map from a feature to its corresponding example. This key gives us just
    # that.
    sample_mapping = tokenised_examples.pop("overflow_to_sample_mapping")

    # We keep the id that gave us this feature and we will store the offset mappings.
    tokenised_examples["id"] = list()

    for i in range(len(tokenised_examples.input_ids)):
        # Grab the sequence corresponding to that example (to know what is the context
        # and what is the question).
        sequence_ids = tokenised_examples.sequence_ids(i)
        context_index = 1

        # One example can give several spans, this is the index of the example
        # containing this span of text.
        sample_index = sample_mapping[i]

        tokenised_examples.id.append(examples["id"][sample_index])

        # Set to (-1, -1) the offset_mapping that are not part of the context so it's
        # easy to determine if a token position is part of the context or not.
        tokenised_examples.offset_mapping[i] = [
            (o if sequence_ids[k] == context_index else (-1, -1))
            for k, o in enumerate(tokenised_examples.offset_mapping[i])
        ]

    return tokenised_examples


def prepare_train_examples(
    examples: "BatchEncoding",
    tokeniser: "PreTrainedTokenizer",
    padding: bool | str = "max_length",
) -> "BatchEncoding":
    """Prepare the features for training.

    Args:
        examples:
            The examples to prepare.
        tokeniser:
            The tokeniser to use to prepare the examples.
        padding (optional):
            Padding strategy passed to the tokeniser. Defaults to ``"max_length"``.

    Returns:
        The prepared examples.
    """
    # Some of the questions have lots of whitespace on the left, which is not useful
    # and will make the truncation of the context fail (the tokenized question will
    # take a lots of space). So we remove that left whitespace

    examples["question"] = [q.lstrip() for q in examples["question"]]

    # Extract special token metadata from the tokeniser
    special_token_metadata = get_special_token_metadata(tokeniser=tokeniser)
    has_cls_token = special_token_metadata["has_cls_token"]
    has_sep_token = special_token_metadata["has_sep_token"]
    cls_token_id = special_token_metadata["cls_token_id"]
    cls_token = special_token_metadata["cls_token"]
    sep_token = special_token_metadata["sep_token"]

    # If the tokeniser is not adding special tokens, then we add them manually
    if not has_cls_token and not has_sep_token:
        examples["question"] = [
            f"{cls_token}{q}{sep_token}" for q in examples["question"]
        ]

        examples["context"] = [f"{c}{sep_token}" for c in examples["context"]]

    # Set the stride used during tokenisation, when the context is long enough to be
    # split into several features. Since we are always keeping the question tokens, we
    # need to make sure that the stride does not exceed the resulting maximum context
    # length.
    max_question_tokens = max(len(tokeniser(q).input_ids) for q in examples["question"])
    num_special_tokens = int(has_cls_token) + int(has_sep_token)
    stride = tokeniser.model_max_length // 4
    stride = min(
        stride,
        tokeniser.model_max_length - stride - max_question_tokens - num_special_tokens,
    )
    stride = max(stride, 0)
    max_length = tokeniser.model_max_length - stride

    # Tokenise our examples with truncation and padding, but keep the overflows using a
    # stride. This results in one example possible giving several features when a
    # context is long, each of those features having a context that overlaps a bit the
    # context of the previous feature.
    tokenised_examples = tokeniser(
        text=examples["question"],
        text_pair=examples["context"],
        truncation="only_second",
        max_length=max_length,
        stride=stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding=padding,
    )

    # Since one example might give us several features if it has a long context, we
    # need a map from a feature to its corresponding example. This key gives us just
    # that
    sample_mapping = tokenised_examples.pop("overflow_to_sample_mapping")

    # The offset mappings will give us a map from token to character position in the
    # original context. This will help us compute the start_positions and
    # end_positions.
    offset_mapping = tokenised_examples.pop("offset_mapping")

    # Initialise the start- and end positions of the answers
    tokenised_examples["start_positions"] = list()
    tokenised_examples["end_positions"] = list()

    for i, offsets in enumerate(offset_mapping):
        # Get the input IDs for the current example
        input_ids = tokenised_examples.input_ids[i]

        # We will label impossible answers with the index of the CLS token
        try:
            cls_index = input_ids.index(cls_token_id)
        except ValueError:
            log_once(
                f"CLS token ID {cls_token_id} not found in input_ids; "
                f"falling back to position 0",
                level=logging.DEBUG,
            )
            cls_index = 0

        # Grab the sequence corresponding to that example (to know what is the context
        # and what is the question).
        sequence_ids = tokenised_examples.sequence_ids(i)

        # Manually ensure that the special tokens are set to None in `sequence_ids`
        for special_token in tokeniser.special_tokens_map.keys():
            if hasattr(tokeniser, f"{special_token}_id"):
                special_token_id = getattr(tokeniser, f"{special_token}_id")
                if special_token_id is not None:
                    sequence_ids = [
                        None if token_id == special_token_id else seq_id
                        for token_id, seq_id in zip(input_ids, sequence_ids)
                    ]

        # One example can give several spans, this is the index of the example
        # containing this span of text.
        sample_index = sample_mapping[i]
        answers = examples["answers"][sample_index]

        # If no answers are given, set the cls_index as answer.
        if len(answers["answer_start"]) == 0:
            tokenised_examples.start_positions.append(cls_index)
            tokenised_examples.end_positions.append(cls_index)

        else:
            # Start/end character index of the answer in the text.
            start_char = answers["answer_start"][0]
            end_char = start_char + len(answers["text"][0])

            # Start token index of the current span in the text.
            try:
                token_start_index = 0
                while sequence_ids[token_start_index] != 1:
                    token_start_index += 1

            # If it turns out that we cannot find the context in the span, then we
            # treat this as an impossible case
            except IndexError:
                tokenised_examples.start_positions.append(cls_index)
                tokenised_examples.end_positions.append(cls_index)
                continue

            # End token index of the current span in the text.
            token_end_index = len(input_ids) - 1
            while sequence_ids[token_end_index] != 1:
                token_end_index -= 1

            # Detect if the answer is out of the span (in which case this feature is
            # labeled with the CLS index).
            if not (
                offsets[token_start_index][0] <= start_char
                and offsets[token_end_index][1] >= end_char
            ):
                tokenised_examples.start_positions.append(cls_index)
                tokenised_examples.end_positions.append(cls_index)

            # Otherwise move the token_start_index and token_end_index to the two ends
            # of the answer. Note: we could go after the last offset if the answer is
            # the last word (edge case).
            else:
                while (
                    token_start_index <= token_end_index
                    and offsets[token_start_index][0] <= start_char
                ):
                    token_start_index += 1
                token_start_index -= 1
                tokenised_examples.start_positions.append(token_start_index)
                while (
                    token_start_index <= token_end_index
                    and offsets[token_end_index][1] >= end_char
                ):
                    token_end_index -= 1
                token_end_index += 1
                tokenised_examples.end_positions.append(token_end_index)
                assert token_end_index >= token_start_index

    return tokenised_examples
