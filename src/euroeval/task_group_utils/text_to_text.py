"""Utility functions related to the text-to-text task group."""

import collections.abc as c
import logging
import typing as t

from ..constants import METRIC_ATTRIBUTES_TAKING_UP_MEMORY
from ..exceptions import InvalidBenchmark
from ..logging_utils import log
from ..metrics import HuggingFaceMetric
from ._common import normalise_model_outputs

if t.TYPE_CHECKING:
    from datasets.arrow_dataset import Dataset
    from transformers.trainer_utils import EvalPrediction

    from ..data_models import BenchmarkConfig, DatasetConfig, GenerativeModelOutput
    from ..types import Labels, Predictions

logger = logging.getLogger("euroeval")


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

    Raises:
        InvalidBenchmark:
            If the metric computation fails.
    """
    model_outputs, labels, predictions = normalise_model_outputs(
        model_outputs_and_labels=model_outputs_and_labels
    )

    predictions = [
        prediction.strip() if isinstance(prediction, str) else prediction
        for prediction in predictions
    ]
    labels = [label.strip() if isinstance(label, str) else label for label in labels]

    results: dict[str, float] = dict()
    for metric in dataset_config.task.metrics:
        # Some metrics can be computed on hardware accelerators. In this case we
        # start by setting the device to the same device as the model
        if (
            isinstance(metric, HuggingFaceMetric)
            and metric.compute_kwargs.get("device", None) == "auto"
        ):
            metric.compute_kwargs["device"] = benchmark_config.device.type

        for _ in range(num_attempts := 5):
            try:
                score: float | None = metric(
                    predictions=list(predictions),
                    references=list(labels),
                    dataset=dataset,
                    dataset_config=dataset_config,
                    benchmark_config=benchmark_config,
                )
                break
            except Exception as e:
                oom_error = [
                    "CUDA out of memory",
                    "CUDA error",
                    "MPS backend out of memory",
                ]
                if not any(error in str(e) for error in oom_error):
                    raise InvalidBenchmark(str(e)) from e

                if (
                    isinstance(metric, HuggingFaceMetric)
                    and metric.compute_kwargs.get("device", "cpu") != "cpu"
                ):
                    metric.compute_kwargs["device"] = "cpu"
                    log(
                        "Out of memory error occurred during the computation of "
                        f"the metric {metric.pretty_name}. Moving the computation "
                        "to the CPU.",
                        level=logging.DEBUG,
                    )
                else:
                    raise InvalidBenchmark(str(e)) from e
            finally:
                for attribute in METRIC_ATTRIBUTES_TAKING_UP_MEMORY:
                    if hasattr(metric, attribute):
                        log(
                            f"Deleting the {attribute!r} attribute of the metric "
                            f"{metric.pretty_name} to free up memory.",
                            level=logging.DEBUG,
                        )
                        delattr(metric, attribute)
        else:
            raise InvalidBenchmark(
                f"Could not compute the metric {metric.pretty_name} after "
                f"{num_attempts} attempts due to out of memory errors."
            )

        # The metric returns None if we are running on multi-GPU and the current
        # process is not the main process
        if score is not None:
            results[metric.name] = score

    return results


def extract_labels_from_generation(
    input_batch: dict[str, list], model_output: "GenerativeModelOutput"
) -> c.Sequence[t.Any]:
    """Extract the predicted labels from the generated output.

    Args:
        input_batch:
            The input batch dictionary.
        model_output:
            The generative model output.

    Returns:
        The predicted labels extracted from the model output sequences.
    """
    return model_output.sequences
