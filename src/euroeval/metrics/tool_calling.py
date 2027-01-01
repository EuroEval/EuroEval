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

# The names that BFCL uses for arrays in the parameter schemas
ARRAY_TYPES = ("array", "tuple", "Array", "ArrayList")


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
    try:
        pred_calls_dict = json.loads(pred_calls_str)
    except (ValueError, RecursionError):
        # The decoder can also reject very long integers or deeply nested output.
        return False

    if not isinstance(pred_calls_dict, dict):
        return False
    pred_calls = pred_calls_dict.get("tool_calls")
    if not isinstance(pred_calls, list):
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
        parameters = _get_subschema(schema=description, key="parameters")
        required_args = parameters.get("required", None)
        properties = _get_subschema(schema=parameters, key="properties")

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
            if not _is_expected_value(
                value=pred_args[key],
                expected_values=values,
                schema=_get_subschema(schema=properties, key=key),
            ):
                return False
    return True


def _get_subschema(schema: dict, key: str) -> dict:
    """Get a part of a parameter schema.

    Args:
        schema:
            The schema to look in.
        key:
            The key of the part.

    Returns:
        The part of the schema, or an empty schema if it is not described.
    """
    subschema = schema.get(key)
    return subschema if isinstance(subschema, dict) else {}


def _is_expected_value(value: object, expected_values: list, schema: dict) -> bool:
    """Check whether a predicted value is among the expected values.

    Args:
        value:
            The predicted value.
        expected_values:
            The values that are accepted.
        schema:
            The parameter schema of the value, which is empty if it is not described.

    Returns:
        Whether the predicted value is accepted.
    """
    return any(
        _matches_expected_value(value=value, expected=expected, schema=schema)
        for expected in expected_values
    )


def _matches_expected_value(value: object, expected: object, schema: dict) -> bool:
    """Check whether a predicted value matches a single expected value.

    BFCL writes an expected object with a list of expected values for each of its keys,
    so the object ``{"size": "large"}`` is expected as ``{"size": ["large"]}``. Objects
    are therefore always compared key by key, also inside arrays, since a prediction
    that is equal to the expected object has copied the lists of expected values.

    Args:
        value:
            The predicted value.
        expected:
            The value that is accepted.
        schema:
            The parameter schema of the value, which is empty if it is not described.

    Returns:
        Whether the predicted value matches the expected value.
    """
    if isinstance(expected, dict):
        if not isinstance(value, dict) or any(key not in expected for key in value):
            return False
        properties = _get_subschema(schema=schema, key="properties")
        for key, reference in expected.items():
            key_schema = _get_subschema(schema=properties, key=key)
            expected_values = _get_expected_values(
                reference=reference, schema=key_schema
            )
            if key not in value:
                # the keys that may be left out have "" among their expected values
                if "" not in expected_values:
                    return False
            elif not _is_expected_value(
                value=value[key], expected_values=expected_values, schema=key_schema
            ):
                return False
        return True

    if isinstance(expected, list):
        item_schema = _get_subschema(schema=schema, key="items")
        return (
            isinstance(value, list)
            and len(value) == len(expected)
            and all(
                _matches_expected_value(
                    value=item, expected=expected_item, schema=item_schema
                )
                for item, expected_item in zip(value, expected)
            )
        )

    return value == expected


def _get_expected_values(reference: object, schema: dict) -> list:
    """Get the expected values of an object key from its reference.

    The reference is normally a list of expected values, but it can also be the expected
    value itself. If the value is an array then both are lists, and a list of expected
    arrays is nested one level deeper than the schema says the array is.

    Args:
        reference:
            The reference of the object key.
        schema:
            The parameter schema of the object key, which is empty if it is not
            described.

    Returns:
        The values that are accepted for the object key.
    """
    if not isinstance(reference, list):
        return [reference]

    array_depth = 0
    while schema.get("type") in ARRAY_TYPES:
        array_depth += 1
        schema = _get_subschema(schema=schema, key="items")

    # [""] only says that the key may be left out
    if reference != [""] and _get_list_depth(value=reference) <= array_depth:
        return [reference]
    return reference


def _get_list_depth(value: object) -> int:
    """Get the number of levels of lists in a value.

    Args:
        value:
            The value to check.

    Returns:
        The number of levels, which is 0 if the value is not a list.
    """
    if not isinstance(value, list):
        return 0
    return 1 + max((_get_list_depth(value=item) for item in value), default=0)


tool_calling_accuracy = ToolCallingAccuracy(
    name="tool_calling_accuracy", pretty_name="Tool Calling Accuracy"
)
