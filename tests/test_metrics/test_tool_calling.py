"""Public-interface tests for tool-calling accuracy."""

import json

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


def test_tool_calling_accuracy_rejects_unknown_arguments(
    benchmark_config: BenchmarkConfig, dataset_config: DatasetConfig
) -> None:
    """Arguments absent from the called function schema invalidate a call.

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
        * 2
    )
    reference = json.dumps([{"f": {"x": [1], "y": ["", 2]}}])

    score = tool_calling_accuracy(
        predictions=[
            json.dumps({"tool_calls": [{"function": "f", "arguments": {"x": 1}}]}),
            json.dumps(
                {"tool_calls": [{"function": "f", "arguments": {"x": 1, "z": 3}}]}
            ),
        ],
        references=[reference, reference],
        dataset=dataset,
        dataset_config=dataset_config,
        benchmark_config=benchmark_config,
    )

    assert score == 0.5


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


def test_tool_calling_accuracy_validates_supplied_optional_values(
    benchmark_config: BenchmarkConfig, dataset_config: DatasetConfig
) -> None:
    """Supplied optional values must match while valid omissions remain allowed.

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
        * 3
    )
    reference = json.dumps([{"f": {"x": [1], "y": ["", 2]}}])

    score = tool_calling_accuracy(
        predictions=[
            json.dumps(
                {"tool_calls": [{"function": "f", "arguments": {"x": 1, "y": 2}}]}
            ),
            json.dumps(
                {"tool_calls": [{"function": "f", "arguments": {"x": 1, "y": 999}}]}
            ),
            json.dumps({"tool_calls": [{"function": "f", "arguments": {"x": 1}}]}),
        ],
        references=[reference, reference, reference],
        dataset=dataset,
        dataset_config=dataset_config,
        benchmark_config=benchmark_config,
    )

    assert score == 2 / 3
