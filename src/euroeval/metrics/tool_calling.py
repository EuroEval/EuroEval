"""Tool calling metric."""

import collections.abc as c
import json
import logging
import typing as t

from ..logging_utils import log_once

if t.TYPE_CHECKING:
    from datasets.arrow_dataset import Dataset

    from ..data_models import BenchmarkConfig, DatasetConfig

from ..metrics.base import Metric


class ToolCallingAccuracy(Metric):
    """Metric for tool calling."""

    def __call__(
        self,
        predictions: c.Sequence,
        references: c.Sequence,
        dataset: "Dataset",
        dataset_config: "DatasetConfig",
        benchmark_config: "BenchmarkConfig",
    ) -> float | None:
        """Calculate tool calling accuracy.

        Args:
            predictions:
                Predicted "labels" - meaning tool calls in this context.
            references:
                Ground truth data - NB: format is different from predictions,
                since ground truth contains lists of possible outputs rather than
                a single 'truth'.
            dataset:
                Dataset - used for tool information like required arguments.
            dataset_config:
                Part of interface - not used here.
            benchmark_config:
                Part of interface - not used here.

        Returns:
            The score (accuracy).
            Returns None if any of predictions, references or dataset["function"]
            sequences are empty - meaning a score could not be calculated.
        """
        function_descriptions = [json.loads(f) for f in dataset["function"]]
        results = []
        for x in zip(predictions, references, function_descriptions):
            results.append(_evaluate_function_toolcall_response(*x))
        if not results:
            return None
        else:
            return sum(results) / len(results)


def _evaluate_function_toolcall_response(
    pred_calls_str: str, ref_calls_str: str, descriptions: list[dict]
) -> bool:
    """Logic to evaluate tool call response against reference (ground truth).

    Args:
        pred_calls_str:
            Predicted function calls as json string
        ref_calls_str:
            Referenced function calls as json string
        descriptions:
            Function descriptions (in dataset and given as input to models)

    Returns:
        True: success, False: failure
    """
    # try deserialize prediction
    try:
        pred_calls_dict = json.loads(pred_calls_str)
        assert isinstance(pred_calls_dict, dict)
        assert "tool_calls" in pred_calls_dict
        pred_calls = pred_calls_dict["tool_calls"]
    except (json.JSONDecodeError, AssertionError):
        return False

    ref_calls = json.loads(ref_calls_str)

    # number of predicted function calls should equal the reference
    if len(pred_calls) != len(ref_calls):
        return False

    for pred_call, ref_call in zip(pred_calls, ref_calls):
        # each predicted function call should be a dict
        if not isinstance(pred_call, dict):
            log_once(
                "Tool call prediction was not a "
                f"dict (got {type(pred_call).__name__}): {pred_call!r}",
                level=logging.DEBUG,
            )
            return False

        # get predicted function name
        if "function" not in pred_call:
            log_once(
                "Tool call prediction missing required keyword 'function'. "
                f"Full pred_call: {pred_call!r}",
                level=logging.DEBUG,
            )
            return False
        else:
            pred_name: str = pred_call["function"]

        # get predicted arguments
        if "arguments" not in pred_call:
            log_once(
                "Tool call prediction missing required keyword 'arguments'. "
                f"Full pred_call: {pred_call!r}",
                level=logging.DEBUG,
            )
            return False
        else:
            pred_args_raw = pred_call["arguments"]
            # Validate that pred_args is actually a dict
            if not isinstance(pred_args_raw, dict):
                log_once(
                    "Tool call prediction 'arguments' was not a dict "
                    f"(got {type(pred_args_raw).__name__}): {pred_args_raw!r}. "
                    f"Full pred_call: {pred_call!r}",
                    level=logging.DEBUG,
                )
                return False
            pred_args: dict = pred_args_raw

        ref_name: str
        ref_args: dict
        # reference calls are packed into an extra list by BFCL default for some reason
        ref_name, ref_args = list(ref_call.items())[0]

        # did we predict the right function to call?
        if pred_name != ref_name:
            return False

        # Match the schema to the called function, not its position in the list.
        description = next(
            (function for function in descriptions if function.get("name") == ref_name),
            None,
        )
        if description is None:
            return False

        # get required arguments from function descriptions
        parameters = description.get("parameters", None)
        required_args = (
            parameters.get("required", None) if isinstance(parameters, dict) else None
        )

        if any(key not in ref_args for key in pred_args):
            return False

        for key, values in ref_args.items():
            # BFCL lists "" among the expected values of an optional argument that
            # may be left out
            if key not in pred_args:
                if "" in values and key not in (required_args or []):
                    continue
                return False
            # every predicted argument should be in the list of expected values
            if not _is_expected_value(value=pred_args[key], expected_values=values):
                return False
    return True


def _is_expected_value(value: object, expected_values: list) -> bool:
    """Check whether a predicted value is among the expected values.

    BFCL writes an expected object with a list of expected values for each of its keys,
    so the object ``{"size": "large"}`` is expected as ``{"size": ["large"]}``. The keys
    that may be left out have "" among their expected values.

    Args:
        value:
            The predicted value.
        expected_values:
            The values that are accepted.

    Returns:
        Whether the predicted value is accepted.
    """
    if value in expected_values:
        return True
    for expected in expected_values:
        if isinstance(value, dict) and isinstance(expected, dict):
            if all(key in expected for key in value) and all(
                _is_expected_value(value=value[key], expected_values=_as_list(options))
                if key in value
                else "" in _as_list(options)
                for key, options in expected.items()
            ):
                return True
        elif isinstance(value, list) and isinstance(expected, list):
            if len(value) == len(expected) and all(
                _is_expected_value(value=item, expected_values=[expected_item])
                for item, expected_item in zip(value, expected)
            ):
                return True
    return False


def _as_list(options: object) -> list:
    """Return the expected values of an object key as a list.

    Args:
        options:
            The expected values, or a single expected value.

    Returns:
        The expected values as a list.
    """
    return options if isinstance(options, list) else [options]


tool_calling_accuracy = ToolCallingAccuracy(
    name="tool_calling_accuracy", pretty_name="Tool Calling Accuracy"
)
