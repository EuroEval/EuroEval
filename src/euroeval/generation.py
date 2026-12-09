"""Functions related to text generation of models."""

import collections.abc as c
import json
import logging
import sys
import typing as t
from pathlib import Path

from datasets import Dataset, concatenate_datasets
from tqdm.auto import tqdm

from .candidate_loglikelihood import select_candidate_label
from .data_models import GenerativeModelOutput, SingleGenerativeModelOutput
from .enums import BatchingPreference, TaskGroup
from .exceptions import InvalidBenchmark, InvalidModel
from .logging_utils import get_pbar, log, log_once
from .metrics.bpc import bpc_metric
from .model_cache import (
    ModelCache,
    load_cached_model_outputs,
    split_dataset_into_cached_and_non_cached,
)
from .utils import clear_memory

if t.TYPE_CHECKING:
    from datasets import DatasetDict

    from .benchmark_modules import BenchmarkModule
    from .data_models import BenchmarkConfig, DatasetConfig, ModelConfig
    from .types import FailedInstance, IterationScores


def _compute_final_scores(
    benchmark_config: "BenchmarkConfig",
    dataset: Dataset,
    dataset_config: "DatasetConfig",
    model: "BenchmarkModule",
    all_bpc_scores: list[float],
    all_preds: list[str],
    ground_truth: list[t.Any],
    failed_instances: list["FailedInstance"],
) -> "IterationScores":
    """Compute final scores based on evaluation mode.

    Args:
        benchmark_config:
            The benchmark configuration.
        dataset:
            The dataset being evaluated.
        dataset_config:
            The dataset configuration.
        model:
            The model for metric computation.
        all_bpc_scores:
            List of BPC scores.
        all_preds:
            List of extracted labels.
        ground_truth:
            List of ground truth labels.
        failed_instances:
            List of failed instances.

    Returns:
        Dictionary of scores including every parser or extraction failure.
    """
    if benchmark_config.use_bits_per_character:
        if all_bpc_scores:
            bpc_score = bpc_metric(
                predictions=all_bpc_scores,
                references=[],
                dataset=dataset,
                dataset_config=dataset_config,
                benchmark_config=benchmark_config,
            )
            return {
                bpc_metric.name: bpc_score if bpc_score is not None else float("inf"),
                "failed_instances": failed_instances,
            }
        else:
            log_once(
                "BPC evaluation requested but no BPC scores were computed. "
                "Assigning infinite BPC (worst score).",
                level=logging.WARNING,
            )
            return {bpc_metric.name: float("inf"), "failed_instances": failed_instances}
    else:
        metrics_scores = model.compute_metrics(
            model_outputs_and_labels=(all_preds, ground_truth),
            dataset=dataset,
            benchmark_config=benchmark_config,
        )
        return {**metrics_scores, "failed_instances": failed_instances}


def _evaluate_candidate_iteration(
    dataset: Dataset,
    model: "BenchmarkModule",
    dataset_config: "DatasetConfig",
    benchmark_config: "BenchmarkConfig",
    cache: ModelCache,
) -> "IterationScores":
    """Score unique cache misses and evaluate every original row in place.

    Args:
        dataset: Prepared rows with prompts and candidate lists.
        model: Model that scores candidate continuations.
        dataset_config: Dataset configuration.
        benchmark_config: Benchmark configuration.
        cache: Candidate output cache for the dataset and model.

    Returns:
        Standard classification metrics from the canonical winning labels.

    Raises:
        InvalidBenchmark: If any row lacks complete candidate scores.
    """
    model_config = model.model_config
    keys = []
    missing: dict[str, int] = {}
    try:
        for index, row in enumerate(dataset):
            key = json.dumps(
                [
                    model_config.model_id,
                    model_config.revision,
                    model_config.param,
                    row["text"],
                    list(
                        zip(
                            row["candidate_labels"],
                            row["candidate_continuations"],
                            strict=True,
                        )
                    ),
                ],
                ensure_ascii=False,
            )
            keys.append(key)
            if key not in cache:
                missing.setdefault(key, index)
        if missing:
            new_rows = dataset.select(list(missing.values()))
            scoring_inputs = {
                name: list(new_rows[name])
                for name in ("text", "candidate_labels", "candidate_continuations")
            }
            output = model.score_candidates(inputs=scoring_inputs)
            if output.candidate_scores is None or output.failed_instances:
                raise InvalidBenchmark("Missing candidate log-likelihood scores")
            for key, labels, continuations, scores in zip(
                missing,
                scoring_inputs["candidate_labels"],
                scoring_inputs["candidate_continuations"],
                output.candidate_scores,
                strict=True,
            ):
                winner = select_candidate_label(labels=labels, scores=scores)
                cache[key] = SingleGenerativeModelOutput(
                    sequence=continuations[labels.index(winner)],
                    predicted_label=winner,
                    candidate_scores=scores,
                )
        predictions = []
        stored_outputs = []
        for key, labels in zip(keys, dataset["candidate_labels"], strict=True):
            stored = cache[key]
            if stored.candidate_scores is None:
                raise InvalidBenchmark("Missing cached candidate scores")
            predictions.append(
                select_candidate_label(labels=labels, scores=stored.candidate_scores)
            )
            stored_outputs.append(stored)
    except (ValueError, KeyError) as error:
        raise InvalidBenchmark(
            f"Candidate log-likelihood evaluation failed: {error}"
        ) from error

    if missing:
        cache.save()
    if benchmark_config.debug:
        debug_log(
            batch=dataset[:],
            model_output=GenerativeModelOutput(
                sequences=[stored.sequence for stored in stored_outputs],
                predicted_labels=predictions,
                candidate_scores=[
                    stored.candidate_scores or {} for stored in stored_outputs
                ],
            ),
            dataset_config=dataset_config,
        )
    references = list(dataset["label"])
    return {
        **model.compute_metrics(
            model_outputs_and_labels=(predictions, references),
            dataset=dataset,
            benchmark_config=benchmark_config,
        ),
        "failed_instances": [],
    }


def debug_log(
    batch: dict[str, t.Any],
    model_output: "GenerativeModelOutput",
    dataset_config: "DatasetConfig",
) -> None:
    """Log inputs and outputs for debugging purposes.

    Args:
        batch:
            The batch of examples to evaluate on.
        model_output:
            The output of the model.
        dataset_config:
            The configuration of the dataset.

    Raises:
        InvalidBenchmark:
            If the dataset is not passed to the metric.
    """
    assert model_output.predicted_labels is not None, (
        "The predicted labels should not be None if the model output is not None."
    )

    match dataset_config.task.task_group:
        case TaskGroup.TOKEN_CLASSIFICATION:
            log_msgs = [""]
            for tokens, predictions, labels in zip(
                batch["tokens"],
                t.cast(c.Sequence[str], model_output.predicted_labels),
                batch["labels"],
            ):
                predictions = [tag.upper() for tag in predictions]
                sample = list(zip(tokens, predictions, labels))
                log_batches = [
                    [("Tokens: ", "Predictions: ", "Labels: ")] + sample[i : i + 10]
                    for i in range(0, len(sample), 10)
                ]
                for log_batch in log_batches:
                    lengths = [len(max(triple, key=len)) for triple in log_batch]
                    log_batch = [
                        [f"{x:<{length}}" for x in triple]
                        for triple, length in zip(log_batch, lengths)
                    ]
                    tokens = [triple[0] for triple in log_batch]
                    predictions = [triple[1] for triple in log_batch]
                    labels = [triple[2] for triple in log_batch]
                    log_msgs.append(
                        "\t".join(tokens)
                        + "\n"
                        + "\t".join(predictions)
                        + "\n"
                        + "\t".join(labels)
                    )
            log("\n\n".join(log_msgs), level=logging.DEBUG)
            return

        case (
            TaskGroup.SEQUENCE_CLASSIFICATION | TaskGroup.MULTIPLE_CHOICE_CLASSIFICATION
        ):
            if "label" in batch:
                labels = [
                    dataset_config.prompt_label_mapping.get(label, label).lower()
                    for label in batch["label"]
                ]
            else:
                labels = [None] * len(model_output.predicted_labels)

        case TaskGroup.QUESTION_ANSWERING:
            model_output.predicted_labels = [
                prediction["prediction_text"]  # ty: ignore[invalid-argument-type]
                for prediction in model_output.predicted_labels
                if isinstance(prediction, dict)
            ]
            labels = [label["answers"]["text"][0] for label in batch["label"]]

        case TaskGroup.TEXT_TO_TEXT:
            labels = batch["target_text"]

        case _:
            raise InvalidBenchmark(
                f"The task group '{dataset_config.task.task_group}' is not supported."
            )

    if "messages" in batch:
        input_texts = [messages[-1]["content"] for messages in batch["messages"]]
    else:
        input_texts = batch["text"]

    metadata_keys: c.Sequence[str] = [
        key
        for key in batch.keys()
        if key not in ["text", "messages", "label", "labels", "target_text"]
    ]

    for idx in range(len(input_texts)):
        data_to_log: dict[str, t.Any] = {
            "Input": input_texts[idx],
            "Raw output": model_output.sequences[idx],
            "Prediction": model_output.predicted_labels[idx],
        }
        if model_output.candidate_scores is not None:
            data_to_log["Candidate log-likelihoods"] = model_output.candidate_scores[
                idx
            ]
        if labels[idx]:
            data_to_log["Label"] = labels[idx]
        data_to_log |= {key.capitalize(): batch[key][idx] for key in metadata_keys}
        log(
            "\n".join(f"{key}: {value!r}" for key, value in data_to_log.items()),
            level=logging.DEBUG,
        )


def _extract_ground_truth(
    non_cached_dataset: Dataset, cached_dataset: Dataset
) -> list[t.Any]:
    """Extract ground truth labels from datasets.

    Args:
        non_cached_dataset:
            The non-cached dataset.
        cached_dataset:
            The cached dataset.

    Returns:
        List of ground truth labels.
    """
    if "label" in non_cached_dataset.column_names:
        non_cached_labels = non_cached_dataset["label"]
        if not isinstance(non_cached_labels, list):
            non_cached_labels = list(non_cached_labels)
        cached_labels = cached_dataset["label"]
        if not isinstance(cached_labels, list):
            cached_labels = list(cached_labels)
        return [
            label.lower() if isinstance(label, str) else label
            for label in non_cached_labels + cached_labels
        ]
    elif "labels" in non_cached_dataset.column_names:
        non_cached_labels = non_cached_dataset["labels"]
        if not isinstance(non_cached_labels, list):
            non_cached_labels = list(non_cached_labels)
        cached_labels = cached_dataset["labels"]
        if not isinstance(cached_labels, list):
            cached_labels = list(cached_labels)
        return [
            [label.lower() if isinstance(label, str) else label for label in label_list]
            for label_list in non_cached_labels + cached_labels
        ]
    elif "target_text" in non_cached_dataset.column_names:
        non_cached_labels = non_cached_dataset["target_text"]
        if not isinstance(non_cached_labels, list):
            non_cached_labels = list(non_cached_labels)
        cached_labels = cached_dataset["target_text"]
        if not isinstance(cached_labels, list):
            cached_labels = list(cached_labels)
        return non_cached_labels + cached_labels
    else:
        log_once(
            "No labels found in the dataset. We assume that this is intentional, and "
            "will not supply any ground truth labels for evaluation.",
            level=logging.DEBUG,
        )
        return []


def _get_iteration_iterator(
    dataset: Dataset, batching_preference: BatchingPreference, progress_bar: bool
) -> c.Iterable:
    """Get the iteration iterator based on batching preference.

    Args:
        dataset:
            The dataset to iterate over.
        batching_preference:
            The model's batching preference.
        progress_bar:
            Whether to show a progress bar.

    Returns:
        An iterable for iterating over the dataset.

    Raises:
        InvalidModel:
            If the batching preference is not supported.
    """
    if batching_preference == BatchingPreference.SINGLE_SAMPLE:
        return get_pbar(iterable=dataset, disable=not progress_bar)
    elif batching_preference == BatchingPreference.ALL_AT_ONCE:
        return [dataset[:]]
    else:
        raise InvalidModel(
            f"The batching preference {batching_preference!r} is "
            "currently not supported."
        )


def _process_batch(
    batch: dict[str, t.Any],
    model: "BenchmarkModule",
    benchmark_config: "BenchmarkConfig",
    dataset_config: "DatasetConfig",
    all_preds: list[str],
    all_bpc_scores: list[float],
    failed_instances: list["FailedInstance"],
    cache: ModelCache,
) -> None:
    """Process a single batch and update accumulators.

    Args:
        batch:
            The batch to process.
        model:
            The model to use for generation.
        benchmark_config:
            The benchmark configuration.
        dataset_config:
            The dataset configuration.
        all_preds:
            Accumulator for extracted labels.
        all_bpc_scores:
            Accumulator for BPC scores.
        failed_instances:
            Accumulator for failed instances.
        cache:
            The model output cache.
    """
    # Ensure batch is in list format
    single_sample_batch = ("text" in batch and isinstance(batch["text"], str)) or (
        "messages" in batch and isinstance(batch["messages"][0], dict)
    )
    if single_sample_batch:
        batch = {key: [value] for key, value in batch.items()}

    # Use score() for BPC, generate() for standard generation
    if benchmark_config.use_bits_per_character:
        model_output = model.score(inputs=batch)  # type: ignore[attr-defined]
    else:
        model_output = model.generate(inputs=batch)

    # In BPC mode we score via prompt_logprobs only
    if not benchmark_config.use_bits_per_character:
        extracted_labels = model.extract_labels_from_generation(
            input_batch=batch, model_output=model_output
        )
        if pred2extracted := dataset_config.prompt_label_mapping:
            extracted_to_predicted = {
                extracted: predicted for predicted, extracted in pred2extracted.items()
            }
            model_output.predicted_labels = [
                extracted_to_predicted.get(label, label).lower()
                if isinstance(label, str)
                else [extracted_to_predicted.get(lbl, lbl).lower() for lbl in label]
                for label in extracted_labels
            ]
        else:
            model_output.predicted_labels = extracted_labels
        offset = len(all_preds)
        for failed_instance in model_output.failed_instances:
            failed_instance["sample_index"] += offset
        all_preds.extend(extracted_labels)

    failed_instances.extend(model_output.failed_instances)

    # Extended logging in debug mode
    if benchmark_config.debug:
        debug_log(batch=batch, model_output=model_output, dataset_config=dataset_config)

    cache.add_to_cache(model_inputs=batch, model_output=model_output)

    # Collect BPC scores
    if benchmark_config.use_bits_per_character and model_output.bpc_scores:
        all_bpc_scores.extend(model_output.bpc_scores)

    # Save cache often in debug mode
    if benchmark_config.debug:
        cache.save()


def generate(
    model: "BenchmarkModule",
    datasets: c.Sequence["DatasetDict"],
    model_config: "ModelConfig",
    dataset_config: "DatasetConfig",
    benchmark_config: "BenchmarkConfig",
) -> c.Sequence["IterationScores"]:
    """Evaluate a model on a dataset through generation.

    Args:
        model:
            The model to evaluate.
        datasets:
            The datasets to evaluate on.
        model_config:
            The configuration of the model.
        benchmark_config:
            The configuration of the benchmark.
        dataset_config:
            The configuration of the dataset.

    Returns:
        A list of dictionaries containing the test scores.

    Raises:
        InvalidBenchmark:
            If all generation iterations fail, or if any candidate scoring fails.
    """  # noqa: DOC502
    # Set up the name of the model output cache. If we are testing then we save the
    # model outputs to a different cache and ensure that that cache is deleted before
    # the next test, to ensure that the tests are independent of each other
    if benchmark_config.debug:
        model_cache_dir = Path.cwd()
    else:
        model_cache_dir = Path(model_config.model_cache_dir)
    cache_suffix = ""
    if benchmark_config.use_candidate_loglikelihood:
        cache_suffix = "-cll"
    elif benchmark_config.use_bits_per_character:
        cache_suffix = "-bpc"
    if hasattr(sys, "_called_from_test"):
        cache_name = (
            f"{dataset_config.name.replace('::', '--')}{cache_suffix}"
            "-model-outputs-test.json"
        )
        (model_cache_dir / cache_name).unlink(missing_ok=True)
    elif benchmark_config.debug:
        cache_name = (
            f"{model_config.model_id}"
            + (f"-{model_config.param}" if model_config.param else "")
            + f"-{dataset_config.name.replace('::', '--')}{cache_suffix}"
            + "-model-outputs.json"
        )
    else:
        cache_name = (
            f"{dataset_config.name.replace('::', '--')}{cache_suffix}"
            "-model-outputs.json"
        )

    cache = ModelCache(
        model_cache_dir=model_cache_dir,
        cache_name=cache_name,
        max_generated_tokens=dataset_config.max_generated_tokens,
        progress_bar=benchmark_config.progress_bar,
        store_metadata=benchmark_config.debug,
        indent_json_when_saving=benchmark_config.debug,
    )

    scores: list["IterationScores"] = list()
    iteration_errors: list["InvalidBenchmark"] = list()
    for idx in get_pbar(
        iterable=range(len(datasets)),
        desc="Benchmarking",
        disable=not benchmark_config.progress_bar,
    ):
        # We tolerate individual iterations failing (e.g. the model refusing to answer
        # in a way that produces no valid label), as long as at least one iteration
        # succeeds. This way we can still report the scores of the successful
        # iterations rather than discarding the entire evaluation.
        try:
            test_scores = generate_single_iteration(
                model=model,
                dataset=datasets[idx]["test"],
                cache=cache,
                dataset_config=dataset_config,
                benchmark_config=benchmark_config,
            )
        except InvalidBenchmark as e:
            if benchmark_config.use_candidate_loglikelihood:
                raise
            log(
                f"Iteration {idx} failed and will be skipped: {e}",
                level=logging.WARNING,
            )
            iteration_errors.append(e)
            clear_memory()
            continue
        log(f"Test scores for iteration {idx}: {test_scores}", level=logging.DEBUG)
        scores.append(test_scores)
        clear_memory()

    # If every iteration that actually ran failed then there is nothing to report, so
    # we raise the first encountered error to abort the evaluation. If no iterations
    # ran at all (e.g. `num_iterations` is zero) there are no errors to raise, and we
    # simply return the empty list of scores, as before.
    if not scores and iteration_errors:
        raise iteration_errors[0]
    if iteration_errors:
        log(
            f"{len(iteration_errors):,} of {len(datasets):,} iterations failed and "
            f"were skipped; reporting the scores of the {len(scores):,} successful "
            "iterations.",
            level=logging.WARNING,
        )

    if not benchmark_config.debug:
        cache.remove()

    return scores


def generate_single_iteration(
    dataset: "Dataset",
    model: "BenchmarkModule",
    dataset_config: "DatasetConfig",
    benchmark_config: "BenchmarkConfig",
    cache: ModelCache,
) -> "IterationScores":
    """Evaluate a model on a dataset in a single iteration through generation.

    Args:
        dataset:
            The dataset to evaluate on.
        model:
            The model to evaluate.
        dataset_config:
            The configuration of the dataset.
        benchmark_config:
            The configuration of the benchmark.
        cache:
            The model output cache.

    Returns:
        A dictionary of scores with 'failed_instances' containing every
        parser or extraction failure. This does not affect task scores or BPC.
    """
    cache.load()
    if benchmark_config.use_candidate_loglikelihood:
        return _evaluate_candidate_iteration(
            dataset=dataset,
            model=model,
            dataset_config=dataset_config,
            benchmark_config=benchmark_config,
            cache=cache,
        )

    # Split dataset into cached and non-cached parts
    if dataset_config.bootstrap_samples:
        cached_dataset, non_cached_dataset = split_dataset_into_cached_and_non_cached(
            dataset=dataset, cache=cache
        )
    else:
        cached_dataset = Dataset.from_dict({})
        non_cached_dataset = dataset

    all_preds: list[str] = []
    all_bpc_scores: list[float] = []
    failed_instances: list["FailedInstance"] = []

    # Process non-cached dataset
    if len(non_cached_dataset) > 0:
        itr = _get_iteration_iterator(
            dataset=non_cached_dataset,
            batching_preference=model.batching_preference,
            progress_bar=benchmark_config.progress_bar,
        )

        for batch in itr:
            assert isinstance(batch, dict), (
                f"Expected a dictionary but got {type(batch)}."
            )
            _process_batch(
                batch=batch,
                model=model,
                benchmark_config=benchmark_config,
                dataset_config=dataset_config,
                all_preds=all_preds,
                all_bpc_scores=all_bpc_scores,
                failed_instances=failed_instances,
                cache=cache,
            )

        if isinstance(itr, tqdm):
            itr.close()
        cache.save()

    # Process cached dataset
    if len(cached_dataset) > 0:
        _process_cached_dataset(
            cached_dataset=cached_dataset,
            model=model,
            benchmark_config=benchmark_config,
            dataset_config=dataset_config,
            cache=cache,
            all_preds=all_preds,
            all_bpc_scores=all_bpc_scores,
            failed_instances=failed_instances,
        )

    # Extract ground truth labels
    ground_truth = _extract_ground_truth(
        non_cached_dataset=non_cached_dataset, cached_dataset=cached_dataset
    )

    # Outputs and references are in fresh-then-cached order, so align row metadata
    # (e.g. tool-calling function schemas) in the same order before scoring.
    if len(cached_dataset) == 0:
        scoring_dataset = non_cached_dataset
    elif len(non_cached_dataset) == 0:
        scoring_dataset = cached_dataset
    else:
        scoring_dataset = concatenate_datasets([non_cached_dataset, cached_dataset])

    # Compute and return final scores
    return _compute_final_scores(
        benchmark_config=benchmark_config,
        dataset=scoring_dataset,
        dataset_config=dataset_config,
        model=model,
        all_bpc_scores=all_bpc_scores,
        all_preds=all_preds,
        ground_truth=ground_truth,
        failed_instances=failed_instances,
    )


def _process_cached_dataset(
    cached_dataset: Dataset,
    model: "BenchmarkModule",
    benchmark_config: "BenchmarkConfig",
    dataset_config: "DatasetConfig",
    cache: ModelCache,
    all_preds: list[str],
    all_bpc_scores: list[float],
    failed_instances: list["FailedInstance"],
) -> None:
    """Process cached dataset and update accumulators.

    Args:
        cached_dataset:
            The cached dataset to process.
        model:
            The model for label extraction.
        benchmark_config:
            The benchmark configuration.
        dataset_config:
            The dataset configuration.
        cache:
            The model output cache.
        all_preds:
            Accumulator for extracted labels.
        all_bpc_scores:
            Accumulator for BPC scores.
        failed_instances:
            Accumulator for failed instances.
    """
    model_output = load_cached_model_outputs(cached_dataset=cached_dataset, cache=cache)
    if not benchmark_config.use_bits_per_character:
        extracted_labels = model.extract_labels_from_generation(
            input_batch=cached_dataset[:], model_output=model_output
        )
        if model_output.predicted_labels is None:
            if pred2extracted := dataset_config.prompt_label_mapping:
                extracted_to_predicted = {
                    extracted: predicted
                    for predicted, extracted in pred2extracted.items()
                }
                model_output.predicted_labels = [
                    extracted_to_predicted.get(label, label).lower()
                    if isinstance(label, str)
                    else [extracted_to_predicted.get(lbl, lbl).lower() for lbl in label]
                    for label in extracted_labels
                ]
            else:
                model_output.predicted_labels = extracted_labels
        offset = len(all_preds)
        for failed_instance in model_output.failed_instances:
            failed_instance["sample_index"] += offset
        all_preds.extend(extracted_labels)

    failed_instances.extend(model_output.failed_instances)

    if benchmark_config.use_bits_per_character and model_output.bpc_scores:
        all_bpc_scores.extend(model_output.bpc_scores)
