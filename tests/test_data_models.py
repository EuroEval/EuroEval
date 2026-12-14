"""Tests for the `data_models` module."""

import inspect
from collections.abc import Generator
from pathlib import Path

import pytest
from click import ParamType
from pydantic import ValidationError

from euroeval import __version__
from euroeval.benchmarker import Benchmarker
from euroeval.data_models import (
    BenchmarkConfig,
    BenchmarkConfigParams,
    BenchmarkResult,
    ResultIdentity,
)
from euroeval.metrics import HuggingFaceMetric, Metric


class TestBenchmarkParametersAreConsistent:
    """Test that the same benchmark parameters are used everywhere."""

    def test_config_params_is_the_same_as_benchmark_config(self) -> None:
        """Test that `BenchmarkConfigParams` agrees with `BenchmarkConfig`."""
        benchmark_config_params = set(
            inspect.signature(BenchmarkConfigParams).parameters.keys()
        ) - {"dataset", "task", "language", "custom_datasets_file"}
        benchmark_config_fields = set(
            inspect.signature(BenchmarkConfig).parameters.keys()
        ) - {"datasets", "tasks", "languages"}
        assert benchmark_config_params == benchmark_config_fields

    def test_config_params_is_the_same_as_benchmark_method(self) -> None:
        """Test that `BenchmarkConfigParams` agrees with `Benchmarker.benchmark`."""
        benchmark_config_params = set(
            inspect.signature(BenchmarkConfigParams).parameters.keys()
        ) - {"run_with_cli"}
        benchmark_method_params = set(
            inspect.signature(Benchmarker.benchmark).parameters.keys()
        ) - {
            "self",
            "model",
            "batch_size",
            "dataset_language",
            "model_language",
            "completed_identities",
            "on_plan",
            "on_result",
            "on_invalid_benchmark",
        }
        assert benchmark_config_params == benchmark_method_params

    def test_config_params_is_the_same_as_benchmarker_init(self) -> None:
        """Test that `BenchmarkConfigParams` agrees with `Benchmarker.__init__`."""
        benchmark_config_params = set(
            inspect.signature(BenchmarkConfigParams).parameters.keys()
        )
        benchmarker_init_params = set(
            inspect.signature(Benchmarker.__init__).parameters.keys()
        ) - {"self", "batch_size", "dataset_language", "model_language"}
        assert benchmark_config_params == benchmarker_init_params

    def test_config_params_is_the_same_as_cli(
        self, cli_params: dict[str, ParamType]
    ) -> None:
        """Test that `BenchmarkConfigParams` agrees with the CLI.

        Args:
            cli_params:
                Cli params supplied to the test.
        """
        benchmark_config_params = set(
            inspect.signature(BenchmarkConfigParams).parameters.keys()
        ) - {"run_with_cli"}
        cli_benchmark_params = set(cli_params.keys()) - {
            "model",
            "batch_size",
            "dataset_language",
            "model_language",
            "help",
        }
        assert benchmark_config_params == cli_benchmark_params


class TestBenchmarkResult:
    """Tests related to the `BenchmarkResult` class."""

    @pytest.fixture(scope="class")
    def benchmark_result(self) -> Generator[BenchmarkResult, None, None]:
        """Fixture for a `BenchmarkResult` object.

        Yields:
            A `BenchmarkResult` object.
        """
        yield BenchmarkResult(
            dataset="dataset",
            model="model",
            generative=False,
            generative_type=None,
            few_shot=True,
            validation_split=False,
            num_model_parameters=100,
            max_sequence_length=100,
            vocabulary_size=100,
            merge=False,
            languages=["da"],
            task="task",
            results=dict(),
        )

    @pytest.fixture(scope="class")
    def results_path(self) -> Generator[Path, None, None]:
        """Fixture for a `Path` object to a results file.

        Yields:
            A `Path` object to a results file.
        """
        results_path = Path(".euroeval_cache/test_results.jsonl")
        results_path.parent.mkdir(parents=True, exist_ok=True)
        yield results_path

    def test_benchmark_result_parameters(
        self, benchmark_result: BenchmarkResult
    ) -> None:
        """Test that the `BenchmarkResult` parameters are correct.

        Args:
            benchmark_result:
                Benchmark result supplied to the test.
        """
        assert benchmark_result.dataset == "dataset"
        assert benchmark_result.model == "model"
        assert benchmark_result.generative is False
        assert benchmark_result.generative_type is None
        assert benchmark_result.few_shot is True
        assert benchmark_result.validation_split is False
        assert benchmark_result.num_model_parameters == 100
        assert benchmark_result.max_sequence_length == 100
        assert benchmark_result.vocabulary_size == 100
        assert benchmark_result.merge is False
        assert benchmark_result.languages == ["da"]
        assert benchmark_result.task == "task"
        assert benchmark_result.results == dict()
        assert benchmark_result.euroeval_version == __version__

    @pytest.mark.parametrize(
        argnames=["config", "expected"],
        argvalues=[
            (
                dict(
                    dataset="dataset",
                    model="model",
                    few_shot=True,
                    validation_split=False,
                    num_model_parameters=100,
                    max_sequence_length=100,
                    vocabulary_size=100,
                    languages=["da"],
                    task="task",
                    results=dict(),
                ),
                BenchmarkResult(
                    dataset="dataset",
                    model="model",
                    merge=False,
                    generative=False,
                    generative_type=None,
                    few_shot=True,
                    validation_split=False,
                    num_model_parameters=100,
                    max_sequence_length=100,
                    vocabulary_size=100,
                    languages=["da"],
                    task="task",
                    results=dict(),
                    use_bits_per_character=False,
                ),
            ),
            (
                dict(
                    dataset="dataset",
                    model="model (few-shot)",
                    validation_split=False,
                    num_model_parameters=100,
                    max_sequence_length=100,
                    vocabulary_size=100,
                    languages=["da"],
                    task="task",
                    results=dict(),
                ),
                BenchmarkResult(
                    dataset="dataset",
                    model="model",
                    merge=False,
                    generative=True,
                    generative_type=None,
                    few_shot=True,
                    validation_split=False,
                    num_model_parameters=100,
                    max_sequence_length=100,
                    vocabulary_size=100,
                    languages=["da"],
                    task="task",
                    results=dict(),
                    use_bits_per_character=False,
                ),
            ),
            (
                dict(
                    dataset="dataset",
                    model="model (val)",
                    few_shot=True,
                    num_model_parameters=100,
                    max_sequence_length=100,
                    vocabulary_size=100,
                    languages=["da"],
                    task="task",
                    results=dict(),
                ),
                BenchmarkResult(
                    dataset="dataset",
                    model="model",
                    merge=False,
                    generative=False,
                    generative_type=None,
                    few_shot=True,
                    validation_split=True,
                    num_model_parameters=100,
                    max_sequence_length=100,
                    vocabulary_size=100,
                    languages=["da"],
                    task="task",
                    results=dict(),
                    use_bits_per_character=False,
                ),
            ),
            (
                dict(
                    dataset="dataset",
                    model="model (few-shot, val)",
                    num_model_parameters=100,
                    max_sequence_length=100,
                    vocabulary_size=100,
                    languages=["da"],
                    task="task",
                    results=dict(),
                ),
                BenchmarkResult(
                    dataset="dataset",
                    model="model",
                    merge=False,
                    generative=True,
                    generative_type=None,
                    few_shot=True,
                    validation_split=True,
                    num_model_parameters=100,
                    max_sequence_length=100,
                    vocabulary_size=100,
                    languages=["da"],
                    task="task",
                    results=dict(),
                    use_bits_per_character=False,
                ),
            ),
        ],
        ids=[
            "normal case",
            "few-shot model name",
            "validation split model name",
            "few-shot and validation split model name",
        ],
    )
    def test_from_dict(self, config: dict, expected: BenchmarkResult) -> None:
        """Test that `BenchmarkResult.from_dict` works as expected.

        Args:
            config:
                Config supplied to the test.
            expected:
                Expected value for this test case.
        """
        assert BenchmarkResult.from_dict(config) == expected

    def test_identity_matches_result_fields(
        self, benchmark_result: BenchmarkResult
    ) -> None:
        """The public identity property reflects its result record.

        Args:
            benchmark_result:
                Result record whose identity is exposed to callers.
        """
        assert benchmark_result.identity == ResultIdentity(
            model=benchmark_result.model,
            dataset=benchmark_result.dataset,
            validation_split=benchmark_result.validation_split,
            few_shot=benchmark_result.few_shot,
        )

    @pytest.mark.parametrize(
        "model", ["synthetic}{model", "x\u0085y", "x\u2028y", "x\u2029y"]
    )
    def test_jsonl_writer_reader_preserves_model_name(
        self, benchmark_result: BenchmarkResult, tmp_path: Path, model: str
    ) -> None:
        """Round-trip valid quoted content through the real JSONL writer and reader.

        Args:
            benchmark_result:
                A synthetic benchmark result without model execution.
            tmp_path:
                Temporary directory for the result file.
            model:
                Model name whose quoted content is not a record boundary.
        """
        original = benchmark_result.model_copy(
            update={"model": model, "results": {"raw": [], "total": {}}}
        )
        path = tmp_path / "results.jsonl"
        original.append_to_results(results_path=path)

        restored = BenchmarkResult.from_jsonl(results_path=path)

        assert len(restored) == 1
        assert restored[0].model == model
        assert restored[0].dataset == original.dataset
        assert restored[0].results == original.results

    @pytest.mark.parametrize(
        ("release_date", "expected"),
        [("2024-02-03", "2024-02-03"), ("not-a-date", None), (None, None)],
    )
    def test_release_date_normalisation(
        self,
        benchmark_result: BenchmarkResult,
        release_date: str | None,
        expected: str | None,
    ) -> None:
        """Missing and malformed release dates remain backwards compatible.

        Args:
            benchmark_result:
                Benchmark result supplied to the test.
            release_date:
                Release date supplied to the test.
            expected:
                Expected value for this test case.
        """
        result = benchmark_result.model_copy(update={"release_date": release_date})
        result = BenchmarkResult.model_validate(result.model_dump())
        assert result.release_date == expected


class TestMetric:
    """Tests for the `Metric` class."""

    def test_attributes_correspond_to_arguments(
        self, metric: HuggingFaceMetric
    ) -> None:
        """Test that the metric config attributes correspond to the arguments.

        Args:
            metric:
                Metric supplied to the test.
        """
        assert (
            metric.name,
            metric.pretty_name,
            metric.huggingface_id,
            metric.results_key,
        ) == ("metric_name", "Metric name", "metric_id", "metric_key")

    def test_default_value_of_compute_kwargs(self, metric: HuggingFaceMetric) -> None:
        """Test that the default value of `compute_kwargs` is an empty dictionary.

        Args:
            metric:
                Metric supplied to the test.
        """
        assert metric.compute_kwargs == dict()

    @pytest.mark.parametrize(
        "inputs,expected",
        [
            (0.5, (50.0, "50.00%")),
            (0.123456, (12.3456, "12.35%")),
            (0.0, (0.0, "0.00%")),
            (1.0, (100.0, "100.00%")),
            (0.999999, (99.9999, "100.00%")),
            (2.0, (200.0, "200.00%")),
            (-1.0, (-100.0, "-100.00%")),
        ],
    )
    def test_default_value_of_postprocessing_fn(
        self, metric: Metric, inputs: float, expected: tuple[float, str]
    ) -> None:
        """Test that the default value of `postprocessing_fn` is correct.

        Args:
            metric:
                Metric supplied to the test.
            inputs:
                Inputs supplied to the test.
            expected:
                Expected value for this test case.
        """
        assert metric.postprocessing_fn(inputs) == expected

    def test_metric_is_object(self, metric: HuggingFaceMetric) -> None:
        """Test that the metric config is a `Metric` object.

        Args:
            metric:
                Metric supplied to the test.
        """
        assert isinstance(metric, Metric)


class TestResultIdentity:
    """Tests for the public result identity contract."""

    def test_is_frozen(self) -> None:
        """Identity instances cannot be changed after construction."""
        identity = ResultIdentity(
            model="model", dataset="dataset", validation_split=True, few_shot=False
        )
        with pytest.raises(ValidationError):
            setattr(identity, "model", "other")

    @pytest.mark.parametrize(
        "values",
        [
            {
                "model": "",
                "dataset": "dataset",
                "validation_split": None,
                "few_shot": None,
            },
            {
                "model": "model",
                "dataset": "",
                "validation_split": None,
                "few_shot": None,
            },
            {
                "model": "model",
                "dataset": "dataset",
                "validation_split": 1,
                "few_shot": None,
            },
            {
                "model": "model",
                "dataset": "dataset",
                "validation_split": None,
                "few_shot": "false",
            },
            {"model": "model", "dataset": "dataset", "validation_split": None},
            {
                "model": "model",
                "dataset": "dataset",
                "validation_split": None,
                "few_shot": None,
                "extra": True,
            },
        ],
    )
    def test_rejects_invalid_values(self, values: dict[str, object]) -> None:
        """Invalid names, flags and field sets are rejected.

        Args:
            values:
                Invalid identity fields to validate.
        """
        with pytest.raises(ValidationError):
            ResultIdentity.model_validate(values)

    def test_validation_and_roundtrip(self) -> None:
        """Valid nullable flags and JSON serialisation preserve identity."""
        identity = ResultIdentity(
            model="model@revision#param",
            dataset="dataset",
            validation_split=None,
            few_shot=False,
        )

        restored = ResultIdentity.model_validate_json(identity.model_dump_json())

        assert restored == identity
        assert restored.model == "model@revision#param"
        assert hash(restored) == hash(identity)
