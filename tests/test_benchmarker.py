"""Tests for the `benchmarker` module."""

import logging
import os
import subprocess
import sys
import time
from collections.abc import Generator, Sequence
from dataclasses import replace
from pathlib import Path
from shutil import rmtree
from types import SimpleNamespace
from typing import Never
from unittest.mock import MagicMock

import pytest
import torch
from requests.exceptions import RequestException
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from euroeval.benchmark_modules import vllm as vllm_module
from euroeval.benchmark_modules.vllm import VLLMModel
from euroeval.benchmarker import Benchmarker, adjust_logging_level, clear_model_cache_fn
from euroeval.data_models import (
    BenchmarkConfig,
    BenchmarkResult,
    DatasetConfig,
    Language,
    ModelConfig,
    Task,
)
from euroeval.enums import (
    GenerativeType,
    InferenceBackend,
    ModelType,
    ShotMode,
    TaskGroup,
)
from euroeval.exceptions import (
    HuggingFaceHubDown,
    NeedsExtraInstalled,
    NeedsSystemDependency,
)
from euroeval.languages import DANISH, get_all_languages
from euroeval.result_cache import get_record
from euroeval.tasks import CONTAMINATION_DETECTION, NER, SENT, get_all_tasks
from euroeval.tokenisation_utils import get_first_label_token_mapping


class TestClearCacheFn:
    """Tests related to the `clear_cache_fn` function."""

    def test_clear_existing_cache(self) -> None:
        """Test that a cache can be cleared."""
        cache_dir = Path(".test_euroeval_cache")
        model_cache_dir = cache_dir / "model_cache"
        example_model_dir = model_cache_dir / "example_model"
        dir_to_be_deleted = example_model_dir / "dir_to_be_deleted"

        dir_to_be_deleted.mkdir(parents=True, exist_ok=True)
        assert dir_to_be_deleted.exists()

        clear_model_cache_fn(cache_dir=cache_dir.as_posix())
        assert not dir_to_be_deleted.exists()
        assert example_model_dir.exists()

        rmtree(path=cache_dir, ignore_errors=True)

    def test_clear_non_existing_cache(self) -> None:
        """Test that no errors are thrown when clearing a non-existing cache."""
        clear_model_cache_fn(cache_dir="does-not-exist")
        rmtree(path="does-not-exist", ignore_errors=True)


class TestCreateModelDatasetMapping:
    """Tests for `Benchmarker._create_model_dataset_mapping`."""

    def test_canary_is_preserved_alongside_supported_zero_shot_dataset(
        self, benchmarker: Benchmarker, model_config: ModelConfig
    ) -> None:
        """The virtual canary bypasses task-group filtering for Laya models.

        Args:
            benchmarker:
                The shared benchmarker fixture.
            model_config:
                Model configuration being evaluated.
        """
        zero_shot_model_config = replace(
            model_config, model_type=ModelType.ZERO_SHOT_CLASSIFIER
        )
        canary_dataset_config = DatasetConfig(
            name="contamination-canary",
            pretty_name="Contamination canary",
            task=CONTAMINATION_DETECTION,
            languages=[Language(code="da", name="Danish")],
        )
        sent_dataset_config = DatasetConfig(
            name="sent-dataset",
            pretty_name="Sentiment dataset",
            source="dataset_id",
            task=SENT,
            languages=[Language(code="da", name="Danish")],
        )

        mapping = benchmarker._create_model_dataset_mapping(
            model_configs=[zero_shot_model_config],
            dataset_configs=[canary_dataset_config, sent_dataset_config],
        )

        assert mapping[zero_shot_model_config] == [
            canary_dataset_config,
            sent_dataset_config,
        ]

    def test_standalone_canary_is_preserved_for_zero_shot_model(
        self, benchmarker: Benchmarker, model_config: ModelConfig
    ) -> None:
        """A Laya-only canary run still includes its virtual dataset.

        Args:
            benchmarker:
                The shared benchmarker fixture.
            model_config:
                Model configuration being evaluated.
        """
        zero_shot_model_config = replace(
            model_config, model_type=ModelType.ZERO_SHOT_CLASSIFIER
        )
        canary_dataset_config = DatasetConfig(
            name="contamination-canary",
            pretty_name="Contamination canary",
            task=CONTAMINATION_DETECTION,
            languages=[Language(code="da", name="Danish")],
        )

        mapping = benchmarker._create_model_dataset_mapping(
            model_configs=[zero_shot_model_config],
            dataset_configs=[canary_dataset_config],
        )

        assert mapping[zero_shot_model_config] == [canary_dataset_config]

    def test_unsupported_task_group_is_filtered_out_for_zero_shot_classifier(
        self, benchmarker: Benchmarker, model_config: ModelConfig
    ) -> None:
        """A NER dataset is filtered out up front for a zero-shot classifier model.

        Args:
            benchmarker:
                The shared benchmarker fixture.
            model_config:
                Model configuration being evaluated.
        """
        zero_shot_model_config = replace(
            model_config, model_type=ModelType.ZERO_SHOT_CLASSIFIER
        )
        ner_dataset_config = DatasetConfig(
            name="ner-dataset",
            pretty_name="NER dataset",
            source="dataset_id",
            task=NER,
            languages=[Language(code="da", name="Danish")],
        )
        sent_dataset_config = DatasetConfig(
            name="sent-dataset",
            pretty_name="Sentiment dataset",
            source="dataset_id",
            task=SENT,
            languages=[Language(code="da", name="Danish")],
        )

        mapping = benchmarker._create_model_dataset_mapping(
            model_configs=[zero_shot_model_config],
            dataset_configs=[ner_dataset_config, sent_dataset_config],
        )

        assert mapping[zero_shot_model_config] == [sent_dataset_config]


class TestDatasetArgumentConflicts:
    """Tests for the mutually exclusive `dataset` and `task` arguments."""

    def test_benchmark_with_dataset_and_language(
        self, benchmarker: Benchmarker, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test that a `language` argument does not conflict with a `dataset`.

        Args:
            benchmarker:
                The shared benchmarker fixture.
            monkeypatch:
                Pytest monkeypatch fixture for replacing dependencies.
        """
        monkeypatch.setattr(
            benchmarker, "_fetch_model_configs", lambda *args, **kwargs: []
        )
        monkeypatch.setattr(
            benchmarker, "_create_model_dataset_mapping", lambda *args, **kwargs: {}
        )
        benchmark_results = benchmarker.benchmark(
            model="dummy", dataset="dansk", language="da"
        )
        assert benchmark_results == []

    def test_benchmark_with_dataset_and_task_raises(
        self, benchmarker: Benchmarker
    ) -> None:
        """Test that specifying both `dataset` and `task` raises an error.

        Args:
            benchmarker:
                The shared benchmarker fixture.
        """
        with pytest.raises(ValueError, match="Only one of `task` and `dataset"):
            benchmarker.benchmark(model="dummy", dataset="dansk", task="classification")

    @pytest.mark.parametrize(
        argnames=["language"],
        argvalues=[("all",), ("da",), (["da"],)],
        ids=["all", "str-code", "list-code"],
    )
    def test_init_with_dataset_and_language(self, language: str | list[str]) -> None:
        """Test that a language selection can be combined with a `dataset`.

        Args:
            language:
                Language configuration supplied by the fixture.
        """
        benchmarker = Benchmarker(
            dataset="dansk", language=language, progress_bar=False, save_results=False
        )
        assert [dataset.name for dataset in benchmarker.benchmark_config.datasets] == [
            "dansk"
        ]

    def test_init_with_dataset_and_task_raises(self) -> None:
        """Test that specifying both `dataset` and `task` raises an error."""
        with pytest.raises(ValueError, match="Only one of `task` and `dataset"):
            Benchmarker(task="classification", dataset="dansk")


class TestDebugStartupVerbosity:
    """Tests for the --debug startup verbosity bug fix."""

    def test_call_debug_true_suppresses_hint(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test that call debug=True suppresses the --verbose hint.

        Args:
            monkeypatch:
                Pytest monkeypatch fixture for replacing dependencies.
        """
        logged_messages: list[str] = []
        monkeypatch.delenv("FULL_LOG", raising=False)

        def mock_log_once(message: str, level: int, prefix: str = "") -> None:
            """Capture the message sent to the one-time logger.

            Args:
                message:
                    Log message passed to the logging helper.
                level:
                    Logging level for the message.
                prefix (optional):
                    Optional prefix added to the log message. Defaults to an
                    empty string.
            """
            logged_messages.append(message)

        monkeypatch.setattr("euroeval.benchmarker.log_once", mock_log_once)
        monkeypatch.setattr("euroeval.benchmarker.log", lambda *args, **kwargs: None)
        monkeypatch.setattr(
            "euroeval.benchmarker.adjust_logging_level", lambda *args, **kwargs: None
        )

        benchmarker = Benchmarker(
            progress_bar=False,
            save_results=False,
            num_iterations=1,
            debug=False,
            run_with_cli=True,
        )

        # Mock the methods that would do real work
        monkeypatch.setattr(
            benchmarker, "_fetch_model_configs", lambda *args, **kwargs: []
        )
        monkeypatch.setattr(
            benchmarker, "_create_model_dataset_mapping", lambda *args, **kwargs: {}
        )

        benchmarker.benchmark(model="test_model", debug=True)

        # Should use the short message (no --verbose hint) when debug=True
        assert any("Started EuroEval run." in msg for msg in logged_messages)
        assert not any(
            "Run with `--verbose` for more information" in msg
            for msg in logged_messages
        )

    def test_init_debug_true_suppresses_hint(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test that init debug=True suppresses the --verbose hint.

        Args:
            monkeypatch:
                Pytest monkeypatch fixture for replacing dependencies.
        """
        logged_messages: list[str] = []
        monkeypatch.delenv("FULL_LOG", raising=False)

        def mock_log_once(message: str, level: int, prefix: str = "") -> None:
            """Capture the message sent to the one-time logger.

            Args:
                message:
                    Log message passed to the logging helper.
                level:
                    Logging level for the message.
                prefix (optional):
                    Optional prefix added to the log message. Defaults to an
                    empty string.
            """
            logged_messages.append(message)

        monkeypatch.setattr("euroeval.benchmarker.log_once", mock_log_once)
        monkeypatch.setattr("euroeval.benchmarker.log", lambda *args, **kwargs: None)
        monkeypatch.setattr(
            "euroeval.benchmarker.adjust_logging_level", lambda *args, **kwargs: None
        )

        benchmarker = Benchmarker(
            progress_bar=False,
            save_results=False,
            num_iterations=1,
            debug=True,
            run_with_cli=True,
        )

        # Mock the methods that would do real work
        monkeypatch.setattr(
            benchmarker, "_fetch_model_configs", lambda *args, **kwargs: []
        )
        monkeypatch.setattr(
            benchmarker, "_create_model_dataset_mapping", lambda *args, **kwargs: {}
        )

        benchmarker.benchmark(model="test_model")

        # Should use the short message (no --verbose hint) when debug=True
        assert any("Started EuroEval run." in msg for msg in logged_messages)
        assert not any(
            "Run with `--verbose` for more information" in msg
            for msg in logged_messages
        )

    def test_non_debug_shows_hint(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test that the normal non-debug case still shows the --verbose hint.

        Args:
            monkeypatch:
                Pytest monkeypatch fixture for replacing dependencies.
        """
        logged_messages: list[str] = []
        monkeypatch.delenv("FULL_LOG", raising=False)

        def mock_log_once(message: str, level: int, prefix: str = "") -> None:
            """Capture the message sent to the one-time logger.

            Args:
                message:
                    Log message passed to the logging helper.
                level:
                    Logging level for the message.
                prefix (optional):
                    Optional prefix added to the log message. Defaults to an
                    empty string.
            """
            logged_messages.append(message)

        monkeypatch.setattr("euroeval.benchmarker.log_once", mock_log_once)
        monkeypatch.setattr("euroeval.benchmarker.log", lambda *args, **kwargs: None)
        monkeypatch.setattr(
            "euroeval.benchmarker.adjust_logging_level", lambda *args, **kwargs: None
        )

        benchmarker = Benchmarker(
            progress_bar=False,
            save_results=False,
            num_iterations=1,
            debug=False,
            run_with_cli=True,
        )

        # Mock the methods that would do real work
        monkeypatch.setattr(
            benchmarker, "_fetch_model_configs", lambda *args, **kwargs: []
        )
        monkeypatch.setattr(
            benchmarker, "_create_model_dataset_mapping", lambda *args, **kwargs: {}
        )

        benchmarker.benchmark(model="test_model")

        # Should show the --verbose hint when debug=False
        assert any(
            "Run with `--verbose` for more information" in msg
            for msg in logged_messages
        )


class TestZeroShotClassifierModelReuse:
    """Tests that zero-shot classifier models are preloaded and reused."""

    def test_zero_shot_classifier_is_not_skipped_by_generative_type_check(
        self,
        benchmarker: Benchmarker,
        dataset_config: DatasetConfig,
        model_config: ModelConfig,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A preloaded zero-shot model without a generative type is benchmarked.

        Args:
            benchmarker:
                The shared benchmarker fixture.
            dataset_config:
                Dataset configuration supplied by the fixture.
            model_config:
                Model configuration being evaluated.
            monkeypatch:
                Pytest monkeypatch fixture for replacing dependencies.
        """
        zero_shot_model_config = replace(
            model_config, model_type=ModelType.ZERO_SHOT_CLASSIFIER
        )
        loaded_model = MagicMock()
        loaded_model.generative_type = None
        assert None not in dataset_config.allowed_generative_types

        monkeypatch.setattr(
            benchmarker,
            "_fetch_model_configs",
            MagicMock(return_value=[zero_shot_model_config]),
        )
        monkeypatch.setattr(
            benchmarker,
            "_create_model_dataset_mapping",
            MagicMock(return_value={zero_shot_model_config: [dataset_config]}),
        )
        monkeypatch.setattr(
            benchmarker,
            "_prepare_pending_benchmarks",
            MagicMock(
                return_value=(
                    loaded_model,
                    [(ShotMode.ZERO_SHOT, dataset_config)],
                    [],
                    None,
                )
            ),
        )
        monkeypatch.setattr(benchmarker, "_check_adapter_requirements", MagicMock())
        benchmark_single_mock = MagicMock()
        monkeypatch.setattr(benchmarker, "_benchmark_single", benchmark_single_mock)
        monkeypatch.setattr(
            benchmarker,
            "_handle_benchmark_result",
            MagicMock(return_value=(1, 0, 0, False)),
        )

        benchmarker.benchmark(model="test_model", dataset="sst5")

        benchmark_single_mock.assert_called_once()

    def test_zero_shot_classifier_model_is_loaded_once_across_datasets(
        self,
        benchmarker: Benchmarker,
        benchmark_config: BenchmarkConfig,
        dataset_config: DatasetConfig,
        model_config: ModelConfig,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """`load_model` is called once and reused across two datasets.

        Args:
            benchmarker:
                The shared benchmarker fixture.
            benchmark_config:
                Configuration for the evaluation run.
            dataset_config:
                Dataset configuration supplied by the fixture.
            model_config:
                Model configuration being evaluated.
            monkeypatch:
                Pytest monkeypatch fixture for replacing dependencies.
        """
        zero_shot_model_config = replace(
            model_config, model_type=ModelType.ZERO_SHOT_CLASSIFIER
        )
        second_dataset_config = DatasetConfig(
            name="dataset-2",
            pretty_name="Dataset 2",
            source="dataset_id",
            task=dataset_config.task,
            languages=dataset_config.languages,
        )

        loaded_model = MagicMock()
        loaded_model.generative_type = None
        loaded_model.num_params = 100
        loaded_model.model_max_length = 512
        loaded_model.vocab_size = 32_000
        loaded_model.prepare_datasets.return_value = MagicMock()

        load_model_mock = MagicMock(return_value=loaded_model)
        monkeypatch.setattr("euroeval.benchmarker.load_model", load_model_mock)
        monkeypatch.setattr("euroeval.benchmarker.enforce_reproducibility", MagicMock())
        monkeypatch.setattr("euroeval.benchmarker.initial_logging", MagicMock())
        monkeypatch.setattr("euroeval.benchmarker.load_data", MagicMock())
        monkeypatch.setattr("euroeval.benchmarker.generate", MagicMock(return_value={}))
        monkeypatch.setattr(
            "euroeval.benchmarker.log_scores", MagicMock(return_value={})
        )

        prepared_model, pending_benchmarks, _, load_error = (
            benchmarker._prepare_pending_benchmarks(
                model_config=zero_shot_model_config,
                datasets=[dataset_config, second_dataset_config],
                benchmark_config=benchmark_config,
                existing_results=[],
            )
        )

        assert load_error is None
        assert prepared_model is loaded_model
        assert load_model_mock.call_count == 1
        assert len(pending_benchmarks) == 2

        for _shot_mode, pending_dataset_config in pending_benchmarks:
            result = benchmarker._benchmark_single(
                model=prepared_model,
                model_config=zero_shot_model_config,
                dataset_config=pending_dataset_config,
                benchmark_config=benchmark_config,
                num_finished_benchmarks=0,
                num_total_benchmarks=len(pending_benchmarks),
            )
            assert isinstance(result, BenchmarkResult)

        assert load_model_mock.call_count == 1
        assert loaded_model.update_dataset_config.call_count == 2


@pytest.fixture(scope="module")
def benchmarker() -> Generator[Benchmarker, None, None]:
    """Provide a benchmarker instance for tests.

    Yields:
        A benchmarker configured without progress bars or result saving.
    """
    yield Benchmarker(progress_bar=False, save_results=False, num_iterations=1)


@pytest.mark.parametrize(
    argnames=["verbose", "expected_logging_level"],
    argvalues=[(False, logging.INFO), (True, logging.DEBUG)],
)
def test_adjust_logging_level(verbose: bool, expected_logging_level: int) -> None:
    """Test that the logging level is adjusted correctly.

    Args:
        verbose:
            Whether verbose logging is enabled.
        expected_logging_level:
            Expected logging level for the verbosity setting.
    """
    logging_level = adjust_logging_level(verbose=verbose, ignore_testing=True)
    assert logging_level == expected_logging_level


@pytest.mark.depends(on=["tests/test_model_loading.py::test_load_dummy_model"])
def test_benchmark_dummy(
    benchmarker: Benchmarker, task: Task, language: Language
) -> None:
    """Test that the dummy model can be benchmarked.

    Args:
        benchmarker:
            The shared benchmarker fixture.
        task:
            Task configuration supplied by the fixture.
        language:
            Language configuration supplied by the fixture.
    """
    benchmark_result = benchmarker.benchmark(
        model="dummy", task=task.name, language=language.code
    )
    assert isinstance(benchmark_result, list)
    assert all(isinstance(result, BenchmarkResult) for result in benchmark_result)


@pytest.mark.depends(on=["tests/test_model_loading.py::test_load_non_generative_model"])
def test_benchmark_encoder(
    benchmarker: Benchmarker, task: Task, language: Language, encoder_model_id: str
) -> None:
    """Test that an encoder model can be benchmarked.

    Args:
        benchmarker:
            The shared benchmarker fixture.
        task:
            Task configuration supplied by the fixture.
        language:
            Language configuration supplied by the fixture.
        encoder_model_id:
            Identifier of the encoder model fixture.
    """
    benchmark_result = None
    for _ in range(10):
        try:
            benchmark_result = benchmarker.benchmark(
                model=encoder_model_id, task=task.name, language=language.code
            )
            break
        except (HuggingFaceHubDown, RequestException, ConnectionError):
            time.sleep(5)
    else:
        pytest.skip(reason="Hugging Face Hub is down, so we skip this test.")
    assert isinstance(benchmark_result, list)
    assert all(isinstance(result, BenchmarkResult) for result in benchmark_result)


@pytest.mark.depends(on=["test_benchmark_encoder"])
def test_benchmark_encoder_no_internet(
    task: Task, language: Language, encoder_model_id: str
) -> None:
    """Test that encoder models can be benchmarked without internet.

    Args:
        task:
            Task configuration supplied by the fixture.
        language:
            Language configuration supplied by the fixture.
        encoder_model_id:
            Identifier of the encoder model fixture.
    """
    # We need a new benchmarker since we only check for internet once per instance
    benchmarker = Benchmarker(progress_bar=False, save_results=False, num_iterations=1)
    benchmark_result = benchmarker.benchmark(
        model=encoder_model_id, task=task.name, language=language.code
    )
    assert isinstance(benchmark_result, list)
    assert all(isinstance(result, BenchmarkResult) for result in benchmark_result)


@pytest.mark.skipif(
    condition=sys.platform == "linux" and not torch.cuda.is_available(),
    reason="Running on Ubuntu but no CUDA available",
)
@pytest.mark.depends(on=["tests/test_model_loading.py::test_load_generative_model"])
def test_benchmark_generative(
    benchmarker: Benchmarker, task: Task, language: Language, generative_model_id: str
) -> None:
    """Test that a generative model can be benchmarked.

    Args:
        benchmarker:
            The shared benchmarker fixture.
        task:
            Task configuration supplied by the fixture.
        language:
            Language configuration supplied by the fixture.
        generative_model_id:
            Identifier of the generative model fixture.
    """
    benchmark_result = benchmarker.benchmark(
        model=generative_model_id, task=task.name, language=language.code
    )
    assert isinstance(benchmark_result, list)
    assert all(isinstance(result, BenchmarkResult) for result in benchmark_result)


@pytest.mark.skipif(
    condition=sys.platform == "linux" and not torch.cuda.is_available(),
    reason="Running on Ubuntu but no CUDA available",
)
@pytest.mark.depends(on=["tests/test_model_loading.py::test_load_generative_model"])
def test_benchmark_generative_adapter(
    benchmarker: Benchmarker,
    task: Task,
    language: Language,
    generative_adapter_model_id: str,
) -> None:
    """Test that a generative adapter model can be benchmarked.

    Args:
        benchmarker:
            The shared benchmarker fixture.
        task:
            Task configuration supplied by the fixture.
        language:
            Language configuration supplied by the fixture.
        generative_adapter_model_id:
            Identifier of the generative adapter model fixture.
    """
    benchmark_result = benchmarker.benchmark(
        model=generative_adapter_model_id, task=task.name, language=language.code
    )
    assert isinstance(benchmark_result, list)
    assert all(isinstance(result, BenchmarkResult) for result in benchmark_result)


@pytest.mark.skipif(
    condition=sys.platform == "linux" and not torch.cuda.is_available(),
    reason="Running on Ubuntu but no CUDA available",
)
@pytest.mark.skip(
    "Benchmarking adapter models without internet access are not implemented yet."
)
@pytest.mark.depends(on=["test_benchmark_generative_adapter"])
def test_benchmark_generative_adapter_no_internet(
    task: Task, language: Language, generative_adapter_model_id: str
) -> None:
    """Test that generative adapter models can be benchmarked without internet.

    Args:
        task:
            Task configuration supplied by the fixture.
        language:
            Language configuration supplied by the fixture.
        generative_adapter_model_id:
            Identifier of the generative adapter model fixture.
    """
    # We need a new benchmarker since we only check for internet once per instance
    benchmarker = Benchmarker(progress_bar=False, save_results=False, num_iterations=1)
    benchmark_result = benchmarker.benchmark(
        model=generative_adapter_model_id, task=task.name, language=language.code
    )
    assert isinstance(benchmark_result, list)
    assert all(isinstance(result, BenchmarkResult) for result in benchmark_result)


@pytest.mark.skipif(
    condition=sys.platform == "linux" and not torch.cuda.is_available(),
    reason="Running on Ubuntu but no CUDA available",
)
@pytest.mark.depends(on=["test_benchmark_generative"])
def test_benchmark_generative_no_internet(
    task: Task, language: Language, generative_model_id: str
) -> None:
    """Test that generative models can be benchmarked without internet.

    Args:
        task:
            Task configuration supplied by the fixture.
        language:
            Language configuration supplied by the fixture.
        generative_model_id:
            Identifier of the generative model fixture.
    """
    # We need a new benchmarker since we only check for internet once per instance
    benchmarker = Benchmarker(progress_bar=False, save_results=False, num_iterations=1)
    benchmark_result = benchmarker.benchmark(
        model=generative_model_id, task=task.name, language=language.code
    )
    assert isinstance(benchmark_result, list)
    assert all(isinstance(result, BenchmarkResult) for result in benchmark_result)


@pytest.mark.skipif(
    condition=subprocess.run(
        ["uv", "run", "ollama", "-v"], capture_output=True
    ).returncode
    != 0,
    reason="Ollama is not available.",
)
def test_benchmark_ollama(
    benchmarker: Benchmarker, task: Task, language: Language, ollama_model_id: str
) -> None:
    """Test that an Ollama model can be benchmarked.

    Args:
        benchmarker:
            The shared benchmarker fixture.
        task:
            Task configuration supplied by the fixture.
        language:
            Language configuration supplied by the fixture.
        ollama_model_id:
            Identifier of the Ollama model fixture.
    """
    benchmark_result = benchmarker.benchmark(
        model=ollama_model_id, task=task.name, language=language.code
    )
    assert isinstance(benchmark_result, list)
    assert all(isinstance(result, BenchmarkResult) for result in benchmark_result)


@pytest.mark.skipif(
    condition=not os.getenv("OPENAI_API_KEY"), reason="OpenAI API key is not available."
)
def test_benchmark_openai(
    benchmarker: Benchmarker, task: Task, language: Language, openai_model_id: str
) -> None:
    """Test that an OpenAI model can be benchmarked.

    Args:
        benchmarker:
            The shared benchmarker fixture.
        task:
            Task configuration supplied by the fixture.
        language:
            Language configuration supplied by the fixture.
        openai_model_id:
            Openai model id value used by the test.
    """
    benchmark_result = benchmarker.benchmark(
        model=openai_model_id, task=task.name, language=language.code
    )
    assert isinstance(benchmark_result, list)
    assert all(isinstance(result, BenchmarkResult) for result in benchmark_result)


@pytest.mark.parametrize(
    ("backend", "expected_dataset_names"),
    [
        (
            InferenceBackend.GLINER,
            ["sent-dataset", "multiple-choice-dataset", "canary-dataset"],
        ),
        (
            InferenceBackend.LAYA,
            ["sent-dataset", "multiple-choice-dataset", "canary-dataset"],
        ),
        (
            InferenceBackend.TYPESAFE,
            ["sent-dataset", "multiple-choice-dataset", "canary-dataset"],
        ),
    ],
)
def test_benchmark_plan_includes_multiple_choice_for_gliner(
    benchmarker: Benchmarker,
    model_config: ModelConfig,
    monkeypatch: pytest.MonkeyPatch,
    backend: InferenceBackend,
    expected_dataset_names: list[str],
) -> None:
    """The public benchmark plan includes GLiNER multiple-choice tasks.

    Args:
        benchmarker:
            The shared benchmarker fixture.
        model_config:
            Model configuration being evaluated.
        monkeypatch:
            Pytest monkeypatch fixture for replacing dependencies.
        backend:
            Inference backend under test.
        expected_dataset_names:
            Expected dataset names in the benchmark plan.
    """
    classifier_config = replace(
        model_config,
        model_type=ModelType.ZERO_SHOT_CLASSIFIER,
        inference_backend=backend,
    )
    sequence_dataset = DatasetConfig(
        name="sent-dataset",
        pretty_name="Sentiment dataset",
        source="dataset_id",
        task=SENT,
        languages=[DANISH],
    )
    multiple_choice_dataset = DatasetConfig(
        name="multiple-choice-dataset",
        pretty_name="Multiple-choice dataset",
        source="dataset_id",
        task=replace(SENT, task_group=TaskGroup.MULTIPLE_CHOICE_CLASSIFICATION),
        languages=[DANISH],
    )
    canary_dataset = DatasetConfig(
        name="canary-dataset",
        pretty_name="Contamination canary",
        source="dataset_id",
        task=CONTAMINATION_DETECTION,
        languages=[DANISH],
    )
    planned_datasets: list[DatasetConfig] = []
    monkeypatch.setattr(
        benchmarker,
        "_fetch_model_configs",
        lambda _model_ids, _benchmark_config: [classifier_config],
    )

    def capture_plan(
        *,
        datasets: Sequence[DatasetConfig],
        model_config: ModelConfig,
        benchmark_config: BenchmarkConfig,
        existing_results: Sequence[BenchmarkResult],
    ) -> tuple[None, list[tuple[ShotMode, DatasetConfig]], list[BenchmarkResult], None]:
        """Capture the benchmark plan for assertions.

        Args:
            datasets:
                Dataset configurations included in the plan.
            model_config:
                Model configuration being evaluated.
            benchmark_config:
                Configuration for the evaluation run.
            existing_results:
                Previously recorded benchmark results.

        Returns:
            The value produced by the test helper.
        """
        planned_datasets.extend(datasets)
        return None, [], [], None

    monkeypatch.setattr(benchmarker, "_prepare_pending_benchmarks", capture_plan)

    benchmarker.benchmark(
        model="fastino/GLiNER2.5-Decide",
        dataset=[sequence_dataset, multiple_choice_dataset, canary_dataset],
        save_results=False,
        progress_bar=False,
    )

    assert [dataset.name for dataset in planned_datasets] == expected_dataset_names


def test_benchmark_result_includes_model_release_date(
    monkeypatch: pytest.MonkeyPatch,
    model_config: ModelConfig,
    dataset_config: DatasetConfig,
    benchmark_config: BenchmarkConfig,
) -> None:
    """A completed evaluation copies model release metadata into its result.

    Args:
        monkeypatch:
            Pytest monkeypatch fixture for replacing dependencies.
        model_config:
            Model configuration being evaluated.
        dataset_config:
            Dataset configuration supplied by the fixture.
        benchmark_config:
            Configuration for the evaluation run.
    """
    dated_config = replace(
        model_config,
        model_id="convaiinnovations/laya-multilingual",
        release_date="2024-02-03",
    )
    model = MagicMock()
    model.num_params = 100
    model.model_max_length = 512
    model.vocab_size = 32_000
    model.generative_type = None
    model.prepare_datasets.return_value = MagicMock()

    monkeypatch.setattr("euroeval.benchmarker.enforce_reproducibility", MagicMock())
    monkeypatch.setattr("euroeval.benchmarker.initial_logging", MagicMock())
    monkeypatch.setattr("euroeval.benchmarker.load_data", MagicMock())
    monkeypatch.setattr(
        "euroeval.benchmarker.load_model", MagicMock(return_value=model)
    )
    monkeypatch.setattr("euroeval.benchmarker.finetune", MagicMock())
    monkeypatch.setattr("euroeval.benchmarker.log_scores", MagicMock(return_value={}))

    result = Benchmarker(progress_bar=False, save_results=False)._benchmark_single(
        model=model,
        model_config=dated_config,
        dataset_config=dataset_config,
        benchmark_config=benchmark_config,
        num_finished_benchmarks=0,
        num_total_benchmarks=1,
    )

    assert isinstance(result, BenchmarkResult)
    assert result.release_date == "2024-02-03"
    assert result.commercially_licensed is True
    assert result.open is True
    assert result.trained_from_scratch is False


def test_benchmark_results_is_a_list(benchmarker: Benchmarker) -> None:
    """Test that the `benchmark_results` property is a list.

    Args:
        benchmarker:
            The shared benchmarker fixture.
    """
    assert isinstance(benchmarker.benchmark_results, list)


def test_download_only_does_not_instantiate_model(
    task: Task,
    language: Language,
    encoder_model_id: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    device: torch.device,
) -> None:
    """Test that download_only mode downloads models without instantiating them.

    Args:
        task:
            Task configuration supplied by the fixture.
        language:
            Language configuration supplied by the fixture.
        encoder_model_id:
            Identifier of the encoder model fixture.
        tmp_path:
            Temporary directory supplied by pytest.
        monkeypatch:
            Pytest monkeypatch fixture for replacing dependencies.
        device:
            Compute device supplied by the fixture.
    """
    if task.name == "translation":
        pytest.skip("Translation tasks require two languages")

    snapshot_download_called = False
    load_model_called = False

    def mock_snapshot_download(*_args, **_kwargs) -> None:
        """Record a model snapshot download request.

        Args:
            _args:
                Positional arguments passed to snapshot download.
            _kwargs:
                Keyword arguments passed to snapshot download.
        """
        nonlocal snapshot_download_called
        snapshot_download_called = True

    def mock_load_model(*_args, **_kwargs) -> Never:
        """Reject an unexpected model load.

        Args:
            _args:
                Positional arguments passed to model loading.
            _kwargs:
                Keyword arguments passed to model loading.

        Raises:
            RuntimeError:
                Always, because download-only mode must not load a model.
        """
        nonlocal load_model_called
        load_model_called = True
        raise RuntimeError("load_model should not be called in download_only mode")

    monkeypatch.setattr(
        "euroeval.benchmarker.snapshot_download", mock_snapshot_download
    )
    monkeypatch.setattr("euroeval.model_loading.load_model", mock_load_model)

    def mock_load_raw_data(*_args, **_kwargs) -> None:
        """Stub raw dataset loading.

        Args:
            _args:
                Positional arguments passed to raw-data loading.
            _kwargs:
                Keyword arguments passed to raw-data loading.
        """
        pass

    monkeypatch.setattr("euroeval.benchmarker.load_raw_data", mock_load_raw_data)

    dataset_config = DatasetConfig(
        task=task,
        languages=[language],
        name="test_dataset",
        pretty_name="Test Dataset",
        source="test/source",
    )

    def mock_metric_download(*_args, **_kwargs) -> None:
        """Stub metric downloads.

        Args:
            _args:
                Positional arguments passed to metric download.
            _kwargs:
                Keyword arguments passed to metric download.
        """
        pass

    for metric in dataset_config.task.metrics:
        monkeypatch.setattr(metric, "download", mock_metric_download)

    model_config = ModelConfig(
        model_id=encoder_model_id,
        revision="main",
        param=None,
        task="test",
        languages=[language],
        inference_backend=InferenceBackend.TRANSFORMERS,
        merge=False,
        model_type=ModelType.ENCODER,
        fresh=True,
        model_cache_dir=str(tmp_path / "models"),
        adapter_base_model_id=None,
    )
    benchmark_config = BenchmarkConfig(
        datasets=[dataset_config],
        languages=[language],
        finetuning_batch_size=1,
        raise_errors=True,
        cache_dir=str(tmp_path / "cache"),
        api_key=None,
        api_base=None,
        api_version=None,
        force=False,
        progress_bar=False,
        save_results=False,
        device=device,
        verbose=False,
        debug=False,
        trust_remote_code=False,
        clear_model_cache=False,
        evaluate_test_split=True,
        few_shot=False,
        num_iterations=1,
        gpu_memory_utilization=0.9,
        attention_backend=None,
        requires_safetensors=False,
        generative_type=None,
        run_with_cli=True,
        max_context_length=None,
        vocabulary_size=None,
        num_parameters=None,
        download_only=True,
    )

    benchmarker = Benchmarker(progress_bar=False, save_results=False, num_iterations=1)
    benchmarker._download(
        dataset_config=dataset_config,
        model_config=model_config,
        benchmark_config=benchmark_config,
    )

    assert snapshot_download_called, "snapshot_download should be called"
    assert not load_model_called, (
        "load_model should NOT be called in download_only mode"
    )


def test_encoder_canary_mixed_run_reuses_ordinary_result_metadata(
    benchmarker: Benchmarker,
    benchmark_config: BenchmarkConfig,
    dataset_config: DatasetConfig,
    model_config: ModelConfig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A mixed encoder run should reuse metadata from its ordinary result.

    Args:
        benchmarker:
            The shared benchmarker fixture.
        benchmark_config:
            Configuration for the evaluation run.
        dataset_config:
            Dataset configuration supplied by the fixture.
        model_config:
            Model configuration being evaluated.
        monkeypatch:
            Pytest monkeypatch fixture for replacing dependencies.
        tmp_path:
            Temporary directory supplied by pytest.
    """
    canary_dataset = DatasetConfig(
        task=CONTAMINATION_DETECTION,
        languages=benchmark_config.languages,
        name="contamination-canary",
    )
    ordinary_result = BenchmarkResult(
        dataset=dataset_config.name,
        task=dataset_config.task.name,
        languages=[language.code for language in dataset_config.languages],
        model="encoder-model",
        results={"raw": [], "total": {}},
        num_model_parameters=456,
        max_sequence_length=768,
        vocabulary_size=64_000,
        merge=False,
        generative=False,
        generative_type=None,
        few_shot=False,
        validation_split=True,
    )
    run_config = replace(
        benchmark_config,
        datasets=[dataset_config, canary_dataset],
        force=True,
        save_results=False,
    )
    encoder_config = replace(
        model_config, model_id="encoder-model", revision="main", fresh=False
    )

    monkeypatch.setattr(benchmarker, "results_path", tmp_path / "results.jsonl")
    monkeypatch.setattr(
        benchmarker, "_build_benchmark_config", lambda **kwargs: run_config
    )
    monkeypatch.setattr(
        benchmarker, "_fetch_model_configs", lambda *args, **kwargs: [encoder_config]
    )
    monkeypatch.setattr(
        benchmarker, "_benchmark_single", lambda **kwargs: ordinary_result
    )
    load_model_mock = MagicMock(side_effect=AssertionError("unexpected model load"))
    monkeypatch.setattr("euroeval.benchmarker.load_model", load_model_mock)

    results = benchmarker.benchmark(model=encoder_config.model_id)

    assert len(results) == 2
    canary_result = results[1]
    assert canary_result.task == CONTAMINATION_DETECTION.name
    assert canary_result.num_model_parameters == ordinary_result.num_model_parameters
    assert canary_result.max_sequence_length == ordinary_result.max_sequence_length
    assert canary_result.vocabulary_size == ordinary_result.vocabulary_size
    assert load_model_mock.call_count == 0


def test_encoder_canary_standalone_uses_supported_metadata_task(
    benchmarker: Benchmarker,
    benchmark_config: BenchmarkConfig,
    model_config: ModelConfig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A standalone encoder canary must not load the virtual text-to-text task.

    Args:
        benchmarker:
            The shared benchmarker fixture.
        benchmark_config:
            Configuration for the evaluation run.
        model_config:
            Model configuration being evaluated.
        monkeypatch:
            Pytest monkeypatch fixture for replacing dependencies.
        tmp_path:
            Temporary directory supplied by pytest.
    """
    canary_dataset = DatasetConfig(
        task=CONTAMINATION_DETECTION,
        languages=benchmark_config.languages,
        name="contamination-canary",
    )
    run_config = replace(
        benchmark_config, datasets=[canary_dataset], force=True, save_results=False
    )
    encoder_config = replace(
        model_config, model_id="encoder-model", revision="main", fresh=False
    )
    metadata_model = MagicMock(
        num_params=123, model_max_length=512, vocab_size=32_000, generative_type=None
    )
    load_model_mock = MagicMock(return_value=metadata_model)

    monkeypatch.setattr(benchmarker, "results_path", tmp_path / "results.jsonl")
    monkeypatch.setattr(
        benchmarker, "_build_benchmark_config", lambda **kwargs: run_config
    )
    monkeypatch.setattr(
        benchmarker, "_fetch_model_configs", lambda *args, **kwargs: [encoder_config]
    )
    monkeypatch.setattr("euroeval.benchmarker.load_model", load_model_mock)

    results = benchmarker.benchmark(model=encoder_config.model_id)

    assert len(results) == 1
    result = results[0]
    assert result.task == CONTAMINATION_DETECTION.name
    assert result.contamination_canary_evidence is not None
    assert result.contamination_canary_evidence["status"] == "not_applicable"
    assert result.contamination_canary_evidence["reason"] == "encoder"
    assert result.num_model_parameters == metadata_model.num_params
    assert load_model_mock.call_args.kwargs["dataset_config"].task != (
        CONTAMINATION_DETECTION
    )


def test_encoder_final_scoring_receives_test_split_config(
    benchmarker: Benchmarker,
    benchmark_config: BenchmarkConfig,
    dataset_config: DatasetConfig,
    model_config: ModelConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A validation request still sends test-split config to the final scorer.

    Args:
        benchmarker:
            The shared benchmarker fixture.
        benchmark_config:
            Configuration for the evaluation run.
        dataset_config:
            Dataset configuration supplied by the fixture.
        model_config:
            Model configuration being evaluated.
        monkeypatch:
            Pytest monkeypatch fixture for replacing dependencies.
    """
    encoder_config = replace(model_config, model_type=ModelType.ENCODER)
    config = replace(
        benchmark_config, datasets=[dataset_config], evaluate_test_split=False
    )
    scoring_configs: list[BenchmarkConfig] = []
    monkeypatch.setattr(
        benchmarker, "_build_benchmark_config", lambda **_kwargs: config
    )
    monkeypatch.setattr(
        benchmarker, "_fetch_model_configs", lambda *_args: [encoder_config]
    )
    monkeypatch.setattr(
        benchmarker,
        "_create_model_dataset_mapping",
        lambda model_configs, datasets: {model: datasets for model in model_configs},
    )
    monkeypatch.setattr(
        benchmarker,
        "_prepare_pending_benchmarks",
        lambda **_kwargs: (
            MagicMock(),
            [(ShotMode.ZERO_SHOT, dataset_config)],
            [],
            None,
        ),
    )
    monkeypatch.setattr(
        benchmarker,
        "_benchmark_single",
        lambda **kwargs: scoring_configs.append(kwargs["benchmark_config"]),
    )
    monkeypatch.setattr(
        benchmarker, "_handle_benchmark_result", lambda **kwargs: (1, 0, 0, False)
    )

    benchmarker.benchmark(model="encoder-model", evaluate_test_split=False)

    assert len(scoring_configs) == 1
    assert scoring_configs[0].evaluate_test_split is True


@pytest.mark.parametrize(
    "requested_test_split",
    [None, False, True],
    ids=["default-validation-request", "explicit-validation-request", "test-request"],
)
def test_encoder_uses_test_split_in_public_benchmark_flow(
    benchmarker: Benchmarker,
    benchmark_config: BenchmarkConfig,
    dataset_config: DatasetConfig,
    model_config: ModelConfig,
    requested_test_split: bool | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Encoder split override reaches cache planning even for val requests.

    Args:
        benchmarker:
            The shared benchmarker fixture.
        benchmark_config:
            Configuration for the evaluation run.
        dataset_config:
            Dataset configuration supplied by the fixture.
        model_config:
            Model configuration being evaluated.
        requested_test_split:
            Requested test-split setting, or None to use the default.
        monkeypatch:
            Pytest monkeypatch fixture for replacing dependencies.
    """
    encoder_config = replace(model_config, model_type=ModelType.ENCODER)
    config = replace(benchmark_config, datasets=[dataset_config])
    observed: list[BenchmarkConfig] = []

    monkeypatch.setattr(
        benchmarker,
        "_build_benchmark_config",
        lambda **kwargs: replace(
            config,
            evaluate_test_split=(
                config.evaluate_test_split
                if kwargs.get("evaluate_test_split") is None
                else kwargs["evaluate_test_split"]
            ),
        ),
    )
    monkeypatch.setattr(
        benchmarker, "_fetch_model_configs", lambda *_args: [encoder_config]
    )
    monkeypatch.setattr(
        benchmarker,
        "_create_model_dataset_mapping",
        lambda model_configs, datasets: {model: datasets for model in model_configs},
    )

    def record_cache_identity(
        model_config: ModelConfig,
        benchmark_plan: Sequence[tuple[ShotMode, DatasetConfig]],
        benchmark_config: BenchmarkConfig,
        benchmark_results: Sequence[BenchmarkResult],
    ) -> tuple[list[tuple[ShotMode, DatasetConfig]], list[BenchmarkResult]]:
        """Record the cache identity configuration.

        Args:
            model_config:
                Model configuration being evaluated.
            benchmark_plan:
                Planned shot-mode and dataset pairs.
            benchmark_config:
                Configuration for the evaluation run.
            benchmark_results:
                Existing benchmark results.

        Returns:
            The value produced by the test helper.
        """
        _ = model_config, benchmark_plan, benchmark_results
        observed.append(benchmark_config)
        return [], []

    monkeypatch.setattr(
        "euroeval.benchmarker.filter_existing_benchmarks", record_cache_identity
    )
    if requested_test_split is None:
        benchmarker.benchmark(model="encoder-model")
    else:
        benchmarker.benchmark(
            model="encoder-model", evaluate_test_split=requested_test_split
        )

    assert observed
    assert all(config.evaluate_test_split is True for config in observed)


def test_fetch_model_configs_keeps_valid_models_when_extra_is_missing(
    benchmarker: Benchmarker,
    model_config: ModelConfig,
    dataset_config: DatasetConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing optional extra does not prevent other selected models running.

    Args:
        benchmarker:
            The shared benchmarker fixture.
        model_config:
            Model configuration being evaluated.
        dataset_config:
            Dataset configuration supplied by the fixture.
        monkeypatch:
            Pytest monkeypatch fixture for replacing dependencies.
    """
    observed: list[ModelConfig] = []

    def get_config(*, model_id: str, benchmark_config: BenchmarkConfig) -> ModelConfig:
        """Return a model configuration or raise for its missing extra.

        Args:
            model_id:
                Identifier of the model being configured.
            benchmark_config:
                Configuration for the evaluation run.

        Returns:
            Model configuration for the requested identifier.

        Raises:
            NeedsExtraInstalled:
                If the requested model requires the unavailable GLiNER extra.
        """
        if model_id == "gliner":
            raise NeedsExtraInstalled(extra="gliner")
        return model_config

    def capture_plan(
        *,
        model_config: ModelConfig,
        datasets: Sequence[DatasetConfig],
        benchmark_config: BenchmarkConfig,
        existing_results: Sequence[BenchmarkResult],
    ) -> tuple[None, list[tuple[ShotMode, DatasetConfig]], list[BenchmarkResult], None]:
        """Capture the benchmark plan for assertions.

        Args:
            model_config:
                Model configuration being evaluated.
            datasets:
                Dataset configurations included in the plan.
            benchmark_config:
                Configuration for the evaluation run.
            existing_results:
                Previously recorded benchmark results.

        Returns:
            The value produced by the test helper.
        """
        observed.append(model_config)
        return None, [], [], None

    monkeypatch.setattr("euroeval.benchmarker.get_model_config", get_config)
    monkeypatch.setattr(benchmarker, "_prepare_pending_benchmarks", capture_plan)
    benchmarker.benchmark(
        model=["gliner", "valid"], dataset=dataset_config, save_results=False
    )

    assert observed == [model_config]


@pytest.mark.parametrize(
    argnames=["few_shot", "evaluate_test_split", "benchmark_results", "expected"],
    argvalues=[
        (False, True, [], False),
        (
            False,
            True,
            [
                BenchmarkResult(
                    model="model_id@revision",
                    dataset="dataset",
                    generative=False,
                    generative_type=None,
                    few_shot=False,
                    validation_split=False,
                    num_model_parameters=100,
                    max_sequence_length=100,
                    vocabulary_size=100,
                    merge=False,
                    languages=["da"],
                    task="task",
                    results=dict(),
                )
            ],
            True,
        ),
        (
            True,
            True,
            [
                BenchmarkResult(
                    model="model_id@revision",
                    dataset="another-dataset",
                    generative=False,
                    generative_type=None,
                    few_shot=False,
                    validation_split=False,
                    num_model_parameters=100,
                    max_sequence_length=100,
                    vocabulary_size=100,
                    merge=False,
                    languages=["da"],
                    task="task",
                    results=dict(),
                )
            ],
            False,
        ),
        (
            True,
            True,
            [
                BenchmarkResult(
                    model="model_id@revision",
                    dataset="dataset",
                    generative=True,
                    generative_type=None,
                    few_shot=False,
                    validation_split=False,
                    num_model_parameters=100,
                    max_sequence_length=100,
                    vocabulary_size=100,
                    merge=False,
                    languages=["da"],
                    task="task",
                    results=dict(),
                )
            ],
            False,
        ),
        (
            True,
            True,
            [
                BenchmarkResult(
                    model="model_id@revision",
                    dataset="dataset",
                    generative=True,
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
            ],
            True,
        ),
        (
            True,
            True,
            [
                BenchmarkResult(
                    model="model_id@revision",
                    dataset="dataset",
                    generative=False,
                    generative_type=None,
                    few_shot=False,
                    validation_split=False,
                    num_model_parameters=100,
                    max_sequence_length=100,
                    vocabulary_size=100,
                    merge=False,
                    languages=["da"],
                    task="task",
                    results=dict(),
                )
            ],
            True,
        ),
        (
            False,
            False,
            [
                BenchmarkResult(
                    model="model_id@revision",
                    dataset="dataset",
                    generative=False,
                    generative_type=None,
                    few_shot=False,
                    validation_split=False,
                    num_model_parameters=100,
                    max_sequence_length=100,
                    vocabulary_size=100,
                    merge=False,
                    languages=["da"],
                    task="task",
                    results=dict(),
                )
            ],
            False,
        ),
        (
            False,
            False,
            [
                BenchmarkResult(
                    model="model_id@revision",
                    dataset="dataset",
                    generative=False,
                    generative_type=None,
                    few_shot=False,
                    validation_split=True,
                    num_model_parameters=100,
                    max_sequence_length=100,
                    vocabulary_size=100,
                    merge=False,
                    languages=["da"],
                    task="task",
                    results=dict(),
                )
            ],
            True,
        ),
        (
            False,
            True,
            [
                BenchmarkResult(
                    model="model_id@revision",
                    dataset="dataset",
                    generative=False,
                    generative_type=None,
                    few_shot=False,
                    validation_split=False,
                    num_model_parameters=100,
                    max_sequence_length=100,
                    vocabulary_size=100,
                    merge=False,
                    languages=["da"],
                    task="task",
                    results=dict(),
                ),
                BenchmarkResult(
                    model="model_id@revision",
                    dataset="dataset",
                    generative=False,
                    generative_type=None,
                    few_shot=False,
                    validation_split=False,
                    num_model_parameters=100,
                    max_sequence_length=100,
                    vocabulary_size=100,
                    merge=False,
                    languages=["da"],
                    task="task",
                    results=dict(),
                ),
            ],
            True,
        ),
    ],
    ids=[
        "empty benchmark results",
        "model has been benchmarked",
        "model has not been benchmarked",
        "model few-shot has not been benchmarked",
        "model few-shot has been benchmarked",
        "model few-shot has been benchmarked, but not generative",
        "model validation split has not been benchmarked",
        "model validation split has been benchmarked",
        "model has been benchmarked twice",
    ],
)
def test_get_record(
    model_config: ModelConfig,
    dataset_config: DatasetConfig,
    benchmark_config: BenchmarkConfig,
    few_shot: bool,
    evaluate_test_split: bool,
    benchmark_results: list[BenchmarkResult],
    expected: bool,
) -> None:
    """Test whether we can correctly check if a model has been benchmarked.

    Args:
        model_config:
            Model configuration being evaluated.
        dataset_config:
            Dataset configuration supplied by the fixture.
        benchmark_config:
            Configuration for the evaluation run.
        few_shot:
            Whether few-shot evaluation is requested.
        evaluate_test_split:
            Whether the test split is evaluated.
        benchmark_results:
            Existing benchmark results.
        expected:
            Whether a matching benchmark record is expected.
    """
    benchmark_config = replace(
        benchmark_config, few_shot=few_shot, evaluate_test_split=evaluate_test_split
    )
    benchmarked = (
        get_record(
            model_config=model_config,
            dataset_config=dataset_config,
            benchmark_config=benchmark_config,
            benchmark_results=benchmark_results,
        )
        is not None
    )
    assert benchmarked == expected


def test_laya_download_only_resolves_root_checkpoint(
    benchmarker: Benchmarker,
    benchmark_config: BenchmarkConfig,
    model_config: ModelConfig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Laya downloads resolve only the root checkpoint, not cache globbing.

    Args:
        benchmarker:
            The shared benchmarker fixture.
        benchmark_config:
            Configuration for the evaluation run.
        model_config:
            Model configuration being evaluated.
        monkeypatch:
            Pytest monkeypatch fixture for replacing dependencies.
        tmp_path:
            Temporary directory supplied by pytest.
    """
    model_cache_dir = tmp_path / "model-cache"
    (model_cache_dir / "other-variant").mkdir(parents=True)
    (model_cache_dir / "other-variant" / "model.safetensors").touch()
    zero_shot_config = replace(
        model_config,
        model_type=ModelType.ZERO_SHOT_CLASSIFIER,
        model_cache_dir=str(model_cache_dir),
        param=None,
    )
    resolver_mock = MagicMock()
    resolved_token = "resolved-token"
    monkeypatch.setattr(
        "euroeval.benchmark_modules.zero_shot_classifier._resolve_checkpoint_path",
        resolver_mock,
    )
    monkeypatch.setattr(
        "euroeval.benchmarker.get_hf_token", lambda **kwargs: resolved_token
    )

    benchmarker._download_model_only(
        model_config=zero_shot_config, benchmark_config=benchmark_config
    )

    resolver_mock.assert_called_once_with(
        model_id=zero_shot_config.model_id,
        cache_dir=str(model_cache_dir),
        token=resolved_token,
    )


@pytest.mark.parametrize("raise_errors", [False, True], ids=["skip", "raise"])
def test_mac_vllm_cpu_fallback_is_skipped_or_raised(
    benchmarker: Benchmarker,
    benchmark_config: BenchmarkConfig,
    dataset_config: DatasetConfig,
    model_config: ModelConfig,
    monkeypatch: pytest.MonkeyPatch,
    raise_errors: bool,
) -> None:
    """Never evaluate when vLLM would run on the CPU on macOS.

    By default the model is skipped with the error logged; with ``raise_errors`` the
    error propagates.

    Args:
        benchmarker:
            The shared benchmarker fixture.
        benchmark_config:
            Configuration for the evaluation run.
        dataset_config:
            Dataset configuration supplied by the fixture.
        model_config:
            Model configuration being evaluated.
        monkeypatch:
            Pytest monkeypatch fixture for replacing dependencies.
        raise_errors:
            Whether the run raises errors instead of logging them.
    """
    config = replace(
        benchmark_config, datasets=[dataset_config], raise_errors=raise_errors
    )
    monkeypatch.setattr(
        benchmarker, "_build_benchmark_config", lambda **_kwargs: config
    )
    generative_config = replace(
        model_config,
        model_type=ModelType.GENERATIVE,
        inference_backend=InferenceBackend.VLLM,
    )
    monkeypatch.setattr(
        benchmarker, "_fetch_model_configs", lambda *_args: [generative_config]
    )
    monkeypatch.setattr(
        benchmarker,
        "_create_model_dataset_mapping",
        lambda model_configs, datasets: {model: datasets for model in model_configs},
    )
    evaluated: list[object] = []
    monkeypatch.setattr(
        benchmarker, "_benchmark_single", lambda **kwargs: evaluated.append(kwargs)
    )
    cpu_platform = MagicMock()
    cpu_platform.is_cpu.return_value = True
    monkeypatch.setattr(vllm_module, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(vllm_module, "current_platform", cpu_platform)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        "euroeval.benchmarker.load_model",
        lambda **kwargs: VLLMModel(**kwargs, log_metadata=False),
    )

    if raise_errors:
        with pytest.raises(NeedsSystemDependency, match="vllm-metal"):
            benchmarker.benchmark(model="mac-model")
    else:
        logged: list[str] = []
        monkeypatch.setattr(
            "euroeval.benchmarker.log",
            lambda message, level, **_kwargs: logged.append(message),
        )
        assert benchmarker.benchmark(model="mac-model") == []
        assert any("vllm-metal" in message for message in logged)
    assert evaluated == []


def test_mixed_models_keep_non_encoder_split_setting(
    benchmarker: Benchmarker,
    benchmark_config: BenchmarkConfig,
    dataset_config: DatasetConfig,
    model_config: ModelConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The encoder override does not change generative or classifier split choices.

    Args:
        benchmarker:
            The shared benchmarker fixture.
        benchmark_config:
            Configuration for the evaluation run.
        dataset_config:
            Dataset configuration supplied by the fixture.
        model_config:
            Model configuration being evaluated.
        monkeypatch:
            Pytest monkeypatch fixture for replacing dependencies.
    """
    configs = [
        replace(model_config, model_id="encoder", model_type=ModelType.ENCODER),
        replace(model_config, model_id="generative", model_type=ModelType.GENERATIVE),
        replace(
            model_config,
            model_id="classifier",
            model_type=ModelType.ZERO_SHOT_CLASSIFIER,
        ),
    ]
    config = replace(
        benchmark_config, datasets=[dataset_config], evaluate_test_split=False
    )
    observed: dict[str, bool] = {}
    monkeypatch.setattr(
        benchmarker, "_build_benchmark_config", lambda **_kwargs: config
    )
    monkeypatch.setattr(benchmarker, "_fetch_model_configs", lambda *_args: configs)
    monkeypatch.setattr(
        benchmarker,
        "_create_model_dataset_mapping",
        lambda model_configs, datasets: {model: datasets for model in model_configs},
    )

    def record_cache_plan(
        model_config: ModelConfig,
        datasets: Sequence[DatasetConfig],
        benchmark_config: BenchmarkConfig,
        existing_results: Sequence[BenchmarkResult],
    ) -> tuple[None, list[tuple[ShotMode, DatasetConfig]], list[BenchmarkResult], None]:
        """Record split configuration for each model.

        Args:
            model_config:
                Model configuration being evaluated.
            datasets:
                Dataset configurations included in the plan.
            benchmark_config:
                Configuration for the evaluation run.
            existing_results:
                Previously recorded benchmark results.

        Returns:
            The value produced by the test helper.
        """
        _ = datasets, existing_results
        observed[model_config.model_id] = benchmark_config.evaluate_test_split
        return None, [], [], None

    monkeypatch.setattr(benchmarker, "_prepare_pending_benchmarks", record_cache_plan)
    benchmarker.benchmark(model=[config.model_id for config in configs])

    assert observed == {"encoder": True, "generative": False, "classifier": False}


def test_served_model_reaches_benchmark_config_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The benchmark call preserves and overrides constructor served identity.

    Args:
        monkeypatch:
            Pytest fixture for replacing model discovery with a deterministic stub.
    """
    configured_benchmarker = Benchmarker(served_model="claes-v1")
    observed: list[str | None] = []

    def capture_config(
        model_ids: Sequence[str], benchmark_config: BenchmarkConfig
    ) -> list[ModelConfig]:
        """Capture the config supplied to model discovery.

        Args:
            model_ids:
                The selected model identifiers.
            benchmark_config:
                The config produced by the public benchmark call.

        Returns:
            No model configs, preventing model or network access.
        """
        observed.append(benchmark_config.served_model)
        return []

    monkeypatch.setattr(configured_benchmarker, "_fetch_model_configs", capture_config)

    configured_benchmarker.benchmark(model="dummy")
    configured_benchmarker.benchmark(model="dummy", served_model="override-v1")

    assert observed == ["claes-v1", "override-v1"]


@pytest.mark.parametrize(
    "language_code", sorted({item.code for item in get_all_languages().values()})
)
@pytest.mark.parametrize("model_type", [ModelType.ENCODER, ModelType.GENERATIVE])
def test_standalone_canary_metadata_labels(
    benchmarker: Benchmarker,
    benchmark_config: BenchmarkConfig,
    model_config: ModelConfig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    language_code: str,
    model_type: ModelType,
) -> None:
    """Standalone canaries use neutral metadata loading in every language.

    Args:
        benchmarker:
            Shared benchmarker fixture.
        benchmark_config:
            Configuration for the evaluation run.
        model_config:
            Model configuration supplied by the fixture.
        monkeypatch:
            Pytest fixture for replacing model and corpus loading.
        tmp_path:
            Isolated output directory.
        language_code:
            Registered language being evaluated.
        model_type:
            Model family whose metadata is loaded.
    """
    languages = [get_all_languages()[language_code]]
    canary_dataset = DatasetConfig(
        task=CONTAMINATION_DETECTION, languages=languages, name="contamination-canary"
    )
    run_config = replace(
        benchmark_config,
        languages=languages,
        datasets=[canary_dataset],
        force=True,
        save_results=False,
    )
    run_model = replace(
        model_config,
        model_id=f"metadata-model-{language_code}",
        revision="main",
        model_type=model_type,
        fresh=False,
    )
    metadata_model = MagicMock(
        num_params=123,
        model_max_length=512,
        vocab_size=3,
        generative_type=(
            GenerativeType.BASE if model_type is ModelType.GENERATIVE else None
        ),
    )
    tokeniser_backend = Tokenizer(
        WordLevel(vocab={"[UNK]": 0, "0": 1, "1": 2}, unk_token="[UNK]")
    )
    tokeniser_backend.pre_tokenizer = Whitespace()
    tokeniser = PreTrainedTokenizerFast(tokenizer_object=tokeniser_backend)

    def load_metadata(
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        benchmark_config: BenchmarkConfig,
    ) -> MagicMock:
        """Exercise metadata-only task preparation without loading weights.

        Args:
            model_config:
                Model configuration being loaded.
            dataset_config:
                Actual metadata configuration selected by the public benchmark call.
            benchmark_config:
                Configuration for the metadata load.

        Returns:
            Weight-free metadata model.
        """
        _ = benchmark_config
        mapping = get_first_label_token_mapping(
            dataset_config=dataset_config,
            model_config=model_config,
            tokeniser=tokeniser,
            generative_type=GenerativeType.BASE,
            log_metadata=False,
        )
        assert mapping is False
        assert dataset_config.task.name == "model-metadata"
        assert dataset_config.task.name not in get_all_tasks()
        assert dataset_config.task.task_group is TaskGroup.SEQUENCE_CLASSIFICATION
        assert dataset_config.task.metrics == []
        assert dataset_config.task.template_dict == {}
        assert dataset_config.labels == ["0", "1"]
        assert dataset_config.id2label == {0: "0", 1: "1"}
        assert dataset_config.prompt_label_mapping == {"0": "0", "1": "1"}
        assert dataset_config.languages == languages
        assert dataset_config.unofficial
        return metadata_model

    load_model_mock = MagicMock(side_effect=load_metadata)
    monkeypatch.setattr(benchmarker, "results_path", tmp_path / "results.jsonl")
    monkeypatch.setattr(
        benchmarker, "_build_benchmark_config", lambda **kwargs: run_config
    )
    monkeypatch.setattr(
        benchmarker, "_fetch_model_configs", lambda *args, **kwargs: [run_model]
    )
    monkeypatch.setattr("euroeval.benchmarker.load_model", load_model_mock)
    monkeypatch.setattr(
        "euroeval.benchmarker.load_canary_prompts",
        MagicMock(side_effect=FileNotFoundError("Synthetic fixture corpus")),
    )

    results = benchmarker.benchmark(model=run_model.model_id)

    assert len(results) == 1
    assert results[0].task == CONTAMINATION_DETECTION.name
    assert results[0].languages == [language_code]
    assert results[0].num_model_parameters == metadata_model.num_params
    assert load_model_mock.call_count == 1


def test_tokenizer_reaches_benchmark_config_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The benchmark call preserves and overrides constructor tokenizer selection.

    Args:
        monkeypatch:
            Pytest fixture for replacing model discovery with a deterministic stub.
    """
    configured_benchmarker = Benchmarker(tokenizer="claes-v1")
    observed: list[str | None] = []

    def capture_config(
        model_ids: Sequence[str], benchmark_config: BenchmarkConfig
    ) -> list[ModelConfig]:
        """Capture the config supplied to model discovery.

        Args:
            model_ids:
                The selected model identifiers.
            benchmark_config:
                The config produced by the public benchmark call.

        Returns:
            No model configs, preventing model or network access.
        """
        observed.append(benchmark_config.tokenizer)
        return []

    monkeypatch.setattr(configured_benchmarker, "_fetch_model_configs", capture_config)

    configured_benchmarker.benchmark(model="dummy")
    configured_benchmarker.benchmark(model="dummy", tokenizer="override-v1")

    assert observed == ["claes-v1", "override-v1"]


def test_zero_shot_canary_standalone_reuses_loaded_model_metadata(
    benchmarker: Benchmarker,
    benchmark_config: BenchmarkConfig,
    model_config: ModelConfig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A standalone Laya canary does not load the model a second time.

    Args:
        benchmarker:
            The shared benchmarker fixture.
        benchmark_config:
            Configuration for the evaluation run.
        model_config:
            Model configuration being evaluated.
        monkeypatch:
            Pytest monkeypatch fixture for replacing dependencies.
        tmp_path:
            Temporary directory supplied by pytest.
    """
    canary_dataset = DatasetConfig(
        task=CONTAMINATION_DETECTION,
        languages=benchmark_config.languages,
        name="contamination-canary",
    )
    run_config = replace(
        benchmark_config, datasets=[canary_dataset], force=True, save_results=False
    )
    zero_shot_config = replace(
        model_config,
        model_id="convaiinnovations/laya",
        revision="main",
        fresh=False,
        model_type=ModelType.ZERO_SHOT_CLASSIFIER,
    )
    metadata_model = MagicMock(
        num_params=123, model_max_length=512, vocab_size=32_000, generative_type=None
    )
    load_model_mock = MagicMock(return_value=metadata_model)

    monkeypatch.setattr(benchmarker, "results_path", tmp_path / "results.jsonl")
    monkeypatch.setattr(
        benchmarker, "_build_benchmark_config", lambda **kwargs: run_config
    )
    monkeypatch.setattr(
        benchmarker, "_fetch_model_configs", lambda *args, **kwargs: [zero_shot_config]
    )
    monkeypatch.setattr("euroeval.benchmarker.load_model", load_model_mock)

    results = benchmarker.benchmark(model=zero_shot_config.model_id)

    assert len(results) == 1
    assert results[0].task == CONTAMINATION_DETECTION.name
    assert results[0].commercially_licensed is True
    assert results[0].open is True
    assert results[0].trained_from_scratch is False
    assert load_model_mock.call_count == 1
    assert load_model_mock.call_args.kwargs["dataset_config"].task != (
        CONTAMINATION_DETECTION
    )
