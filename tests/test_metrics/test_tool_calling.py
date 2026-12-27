"""Public-interface tests for tool-calling accuracy."""

import json

import pytest
from datasets import Dataset

from euroeval.data_models import BenchmarkConfig, DatasetConfig
from euroeval.metrics.tool_calling import tool_calling_accuracy


def test_tool_calling_accuracy_allows_omitting_optional_arguments(
    benchmark_config: BenchmarkConfig, dataset_config: DatasetConfig
) -> None:
    """An argument whose expected values include "" may be left out.

    The schema here has no `required` list, as in BFCL's `live_simple_87-48-0`.

    Args:
        benchmark_config:
            Benchmark configuration exercised by the test.
        dataset_config:
            Dataset configuration exercised by the test.
    """
    dataset = Dataset.from_list(
        [{"function": json.dumps([{"name": "get_current_loc", "parameters": {}}])}] * 2
    )
    reference = json.dumps(
        [
            {
                "get_current_loc": {
                    "coordinate_format": ["DMS"],
                    "include_altitude": [True],
                    "timeout": ["", 30],
                }
            }
        ]
    )

    score = tool_calling_accuracy(
        predictions=[
            json.dumps(
                {
                    "tool_calls": [
                        {
                            "function": "get_current_loc",
                            "arguments": {
                                "coordinate_format": "DMS",
                                "include_altitude": True,
                            },
                        }
                    ]
                }
            ),
            json.dumps(
                {
                    "tool_calls": [
                        {
                            "function": "get_current_loc",
                            "arguments": {"coordinate_format": "DMS", "timeout": 30},
                        }
                    ]
                }
            ),
        ],
        references=[reference, reference],
        dataset=dataset,
        dataset_config=dataset_config,
        benchmark_config=benchmark_config,
    )

    assert score == 0.5


@pytest.mark.parametrize(
    "prediction",
    [
        "null",
        "[]",
        "{}",
        '{"tool_calls": null}',
        '{"tool_calls": 3}',
        '{"tool_calls": true}',
        '{"tool_calls": "f"}',
        pytest.param('{"tool_calls": ' + "[" * 10_000, id="repeated-opening-brackets"),
        pytest.param('{"tool_calls": ' + "9" * 10_000 + "}", id="long-integer"),
    ],
)
def test_tool_calling_accuracy_rejects_invalid_predictions(
    prediction: str, benchmark_config: BenchmarkConfig, dataset_config: DatasetConfig
) -> None:
    """An invalid prediction counts as a failed call without losing the next score.

    Args:
        prediction: The raw model output for the first example.
        benchmark_config: Benchmark configuration exercised by the test.
        dataset_config: Dataset configuration exercised by the test.
    """
    dataset = Dataset.from_list(
        [{"function": json.dumps([{"name": "f", "parameters": {}}])}] * 2
    )
    reference = json.dumps([{"f": {}}])

    score = tool_calling_accuracy(
        predictions=[
            prediction,
            json.dumps({"tool_calls": [{"function": "f", "arguments": {}}]}),
        ],
        references=[reference, reference],
        dataset=dataset,
        dataset_config=dataset_config,
        benchmark_config=benchmark_config,
    )

    assert score == 0.5


@pytest.mark.parametrize(
    ("items", "expected"),
    [
        (
            [
                {"item": "burgers", "quantity": 5},
                {"item": "chicken wings", "quantity": 6},
            ],
            1.0,
        ),
        (
            [
                {"item": ["burgers"], "quantity": [5]},
                {"item": "chicken wings", "quantity": 6},
            ],
            0.0,
        ),
        (
            [
                {"item": ["burgers"], "quantity": [5]},
                {"item": ["chicken wings"], "quantity": [6]},
            ],
            0.0,
        ),
        ([{"item": "burgers", "quantity": 5}], 0.0),
    ],
)
def test_tool_calling_accuracy_rejects_objects_copied_from_reference(
    items: list[dict[str, object]],
    expected: float,
    benchmark_config: BenchmarkConfig,
    dataset_config: DatasetConfig,
) -> None:
    """An object that copies the lists of expected values is not a correct object.

    The function and the reference have the same form as in BFCL's
    `live_multiple_63-25-0`.

    Args:
        items: Array of objects supplied as an argument to the tool call.
        expected: Required accuracy for this individual call.
        benchmark_config: Benchmark configuration exercised by the test.
        dataset_config: Dataset configuration exercised by the test.
    """
    function = {
        "name": "order",
        "parameters": {
            "type": "dict",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "dict",
                        "properties": {
                            "item": {"type": "string"},
                            "quantity": {"type": "integer"},
                        },
                    },
                }
            },
            "required": ["items"],
        },
    }
    reference = {
        "order": {
            "items": [
                [
                    {"item": ["burgers"], "quantity": [5]},
                    {"item": ["chicken wings"], "quantity": [6]},
                ]
            ]
        }
    }

    score = tool_calling_accuracy(
        predictions=[
            json.dumps(
                {"tool_calls": [{"function": "order", "arguments": {"items": items}}]}
            )
        ],
        references=[json.dumps([reference])],
        dataset=Dataset.from_list([{"function": json.dumps([function])}]),
        dataset_config=dataset_config,
        benchmark_config=benchmark_config,
    )

    assert score == expected


@pytest.mark.parametrize(
    ("arguments", "expected"), [({"x": 1}, 1.0), ({"x": 1, "z": 3}, 0.0)]
)
def test_tool_calling_accuracy_rejects_unknown_arguments(
    arguments: dict[str, int],
    expected: float,
    benchmark_config: BenchmarkConfig,
    dataset_config: DatasetConfig,
) -> None:
    """Arguments absent from the called function schema invalidate a call.

    Args:
        arguments: Arguments supplied to the tool call.
        expected: Required accuracy for this individual call.
        benchmark_config: Benchmark configuration exercised by the test.
        dataset_config: Dataset configuration exercised by the test.
    """
    dataset = Dataset.from_list(
        [
            {
                "function": json.dumps(
                    [
                        {
                            "name": "f",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "x": {"type": "integer"},
                                    "y": {"type": "integer"},
                                },
                                "required": ["x"],
                            },
                        }
                    ]
                )
            }
        ]
    )
    reference = json.dumps([{"f": {"x": [1], "y": ["", 2]}}])

    score = tool_calling_accuracy(
        predictions=[
            json.dumps({"tool_calls": [{"function": "f", "arguments": arguments}]})
        ],
        references=[reference],
        dataset=dataset,
        dataset_config=dataset_config,
        benchmark_config=benchmark_config,
    )

    assert score == expected


@pytest.mark.parametrize("reference", [["a", "b"], [["a", "b"]], [["c"], ["a", "b"]]])
@pytest.mark.parametrize(
    ("tags", "expected"),
    [(["a", "b"], 1.0), ("a", 0.0), (["a"], 0.0), ([["a", "b"]], 0.0)],
)
def test_tool_calling_accuracy_scores_arrays_in_object_arguments(
    tags: object,
    expected: float,
    reference: list[object],
    benchmark_config: BenchmarkConfig,
    dataset_config: DatasetConfig,
) -> None:
    """The reference of an array in an object is the array or a list of arrays.

    Args:
        tags: Value supplied for the array in the object.
        expected: Required accuracy for this individual call.
        reference: Reference of the array in the object.
        benchmark_config: Benchmark configuration exercised by the test.
        dataset_config: Dataset configuration exercised by the test.
    """
    function = {
        "name": "f",
        "parameters": {
            "type": "dict",
            "properties": {
                "metadata": {
                    "type": "dict",
                    "properties": {
                        "tags": {"type": "array", "items": {"type": "string"}}
                    },
                }
            },
            "required": ["metadata"],
        },
    }

    score = tool_calling_accuracy(
        predictions=[
            json.dumps(
                {
                    "tool_calls": [
                        {"function": "f", "arguments": {"metadata": {"tags": tags}}}
                    ]
                }
            )
        ],
        references=[json.dumps([{"f": {"metadata": [{"tags": reference}]}}])],
        dataset=Dataset.from_list([{"function": json.dumps([function])}]),
        dataset_config=dataset_config,
        benchmark_config=benchmark_config,
    )

    assert score == expected


@pytest.mark.parametrize(
    ("preferences", "expected"),
    [
        ({"size": "large", "milk": "oat"}, 1.0),
        ({"size": "large"}, 1.0),
        ({"size": "small"}, 0.0),
        ({"milk": "oat"}, 0.0),
        ({"size": "large", "sugar": "none"}, 0.0),
        ({"size": ["large", "big"], "milk": ["", "oat"]}, 0.0),
    ],
)
def test_tool_calling_accuracy_scores_object_arguments(
    preferences: dict[str, object],
    expected: float,
    benchmark_config: BenchmarkConfig,
    dataset_config: DatasetConfig,
) -> None:
    """BFCL lists the expected values of each key in an object argument.

    The reference has the same form as in BFCL's `live_multiple_0-0-0`.

    Args:
        preferences: Object supplied as an argument to the tool call.
        expected: Required accuracy for this individual call.
        benchmark_config: Benchmark configuration exercised by the test.
        dataset_config: Dataset configuration exercised by the test.
    """
    score = tool_calling_accuracy(
        predictions=[
            json.dumps(
                {
                    "tool_calls": [
                        {
                            "function": "change_drink",
                            "arguments": {
                                "new_preferences": preferences,
                                "extras": [{"name": "syrup"}],
                            },
                        }
                    ]
                }
            )
        ],
        references=[
            json.dumps(
                [
                    {
                        "change_drink": {
                            "new_preferences": [
                                {"size": ["large", "big"], "milk": ["", "oat"]}
                            ],
                            "extras": [[{"name": ["syrup"]}]],
                        }
                    }
                ]
            )
        ],
        dataset=Dataset.from_list(
            [{"function": json.dumps([{"name": "change_drink", "parameters": {}}])}]
        ),
        dataset_config=dataset_config,
        benchmark_config=benchmark_config,
    )

    assert score == expected


def test_tool_calling_accuracy_uses_called_function_schema(
    benchmark_config: BenchmarkConfig, dataset_config: DatasetConfig
) -> None:
    """Required arguments come from the schema matching the called function.

    Args:
        benchmark_config:
            Benchmark configuration exercised by the test.
        dataset_config:
            Dataset configuration exercised by the test.
    """
    dataset = Dataset.from_list(
        [
            {
                "function": json.dumps(
                    [
                        {"name": "decoy", "parameters": {"required": ["other"]}},
                        {"name": "target", "parameters": {"required": ["arg"]}},
                    ]
                )
            }
        ]
    )

    score = tool_calling_accuracy(
        predictions=[
            json.dumps(
                {"tool_calls": [{"function": "target", "arguments": {"arg": "wrong"}}]}
            )
        ],
        references=[json.dumps([{"target": {"arg": ["expected"]}}])],
        dataset=dataset,
        dataset_config=dataset_config,
        benchmark_config=benchmark_config,
    )

    assert score == 0.0


@pytest.mark.parametrize(
    ("arguments", "expected_values", "expected"),
    [
        ({"x": 1, "y": 2}, ["", 2], 1.0),
        ({"x": 1, "y": 999}, ["", 2], 0.0),
        ({"x": 1}, ["", 2], 1.0),
        ({"x": 1}, [2], 0.0),
        ({"x": 1, "metadata": {"tags": ["a", "b"]}}, ["", 2], 1.0),
        ({"x": 1, "metadata": {"tags": ["wrong"]}}, ["", 2], 0.0),
        ({"x": 1, "metadata": {"tags": "a"}}, ["", 2], 0.0),
        ({"x": 1, "metadata": {"tags": ["a"]}}, ["", 2], 0.0),
    ],
)
def test_tool_calling_accuracy_validates_supplied_optional_values(
    arguments: dict[str, object],
    expected_values: list[object],
    expected: float,
    benchmark_config: BenchmarkConfig,
    dataset_config: DatasetConfig,
) -> None:
    """Validate supplied optional values and permit valid omissions.

    Args:
        arguments: Arguments supplied to the tool call.
        expected_values: Accepted reference values for optional arguments.
        expected: Required accuracy for this individual call.
        benchmark_config: Benchmark configuration exercised by the test.
        dataset_config: Dataset configuration exercised by the test.
    """
    dataset = Dataset.from_list(
        [
            {
                "function": json.dumps(
                    [
                        {
                            "name": "f",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "x": {"type": "integer"},
                                    "y": {"type": "integer"},
                                    "metadata": {
                                        "type": "object",
                                        "properties": {
                                            "tags": {
                                                "type": "array",
                                                "items": {"type": "string"},
                                            }
                                        },
                                    },
                                },
                                "required": ["x"],
                            },
                        }
                    ]
                )
            }
        ]
    )
    reference = json.dumps(
        [
            {
                "f": {
                    "x": [1],
                    "y": expected_values,
                    "metadata": ["", {"tags": ["a", "b"]}],
                }
            }
        ]
    )

    score = tool_calling_accuracy(
        predictions=[
            json.dumps({"tool_calls": [{"function": "f", "arguments": arguments}]})
        ],
        references=[reference],
        dataset=dataset,
        dataset_config=dataset_config,
        benchmark_config=benchmark_config,
    )

    assert score == expected
