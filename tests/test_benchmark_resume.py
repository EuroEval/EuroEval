"""Public-interface tests for resuming benchmark evaluations."""

from collections.abc import Callable, Generator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest

import euroeval.benchmarker as benchmarker_module
from euroeval.benchmarker import Benchmarker
from euroeval.data_models import (
    BenchmarkResult,
    DatasetConfig,
    ModelConfig,
    ResultIdentity,
)
from euroeval.enums import GenerativeType, ModelType, ShotMode


class FakeModel:
    """Small model adapter for exercising benchmark orchestration."""

    generative_type = GenerativeType.INSTRUCTION_TUNED
    num_params = 1
    model_max_length = 512
    vocab_size = 128
    benchmark_config: object | None = None

    def __init__(self) -> None:
        """Initialise model resource state."""
        self.closed = False

    def close(self) -> None:
        """Record release of the model resource."""
        self.closed = True

    def prepare_datasets(
        self, datasets: Sequence[object], task: object
    ) -> Sequence[object]:
        """Return the supplied datasets unchanged."""
        return datasets

    def update_dataset_config(self, dataset_config: DatasetConfig) -> None:
        """Accept a dataset configuration without model-specific work."""


@pytest.fixture
def benchmarker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, model_config: ModelConfig
) -> Generator[tuple[Benchmarker, list[FakeModel]], None, None]:
    """Provide a benchmarker whose external model and metric work is lightweight.

    Yields:
        A benchmarker and the fake models it loads.
    """
    monkeypatch.chdir(tmp_path)
    models: list[FakeModel] = []

    def resolve_model(model_id: str, **kwargs: object) -> ModelConfig:
        """Return a deterministic local model configuration."""
        revision, separator, param = model_id.partition("#")
        root, revision_separator, revision_name = revision.partition("@")
        return replace(
            model_config,
            model_id=root,
            revision=revision_name if revision_separator else "main",
            param=param if separator else None,
            model_type=ModelType.GENERATIVE,
            task="text-generation",
            fresh=False,
        )

    def load_fake_model(**kwargs: object) -> FakeModel:
        """Create and retain a closable fake model.

        Returns:
            A newly created fake model.
        """
        model = FakeModel()
        models.append(model)
        return model

    monkeypatch.setattr(benchmarker_module, "get_model_config", resolve_model)
    monkeypatch.setattr(benchmarker_module, "load_model", load_fake_model)
    monkeypatch.setattr(benchmarker_module, "load_data", lambda **kwargs: [])
    monkeypatch.setattr(benchmarker_module, "generate", lambda **kwargs: [])
    monkeypatch.setattr(benchmarker_module, "log_scores", lambda **kwargs: {})
    yield Benchmarker(progress_bar=False, save_results=False), models


def test_cached_result_is_returned_without_replaying_callback(
    benchmarker: tuple[Benchmarker, list[FakeModel]], dataset_config: DatasetConfig
) -> None:
    """A result cache hit is returned, but not announced as newly completed."""
    runner, _ = benchmarker
    runner = Benchmarker(progress_bar=False, save_results=True, force=False)
    runner.results_path = Path("cached-results.jsonl")
    first = run_benchmark(runner, dataset_config, save_results=True, force=False)
    calls: list[BenchmarkResult] = []

    cached = runner.benchmark(
        model="model-a",
        dataset=[dataset_config],
        progress_bar=False,
        force=False,
        generative_type=GenerativeType.INSTRUCTION_TUNED,
        few_shot=ShotMode.AUTO,
        on_result=calls.append,
    )

    assert first
    assert {item.identity for item in cached} == {item.identity for item in first}
    assert calls == []


def run_benchmark(
    benchmarker: Benchmarker,
    dataset_config: DatasetConfig,
    model: str | Sequence[str] = "model-a",
    completed_identities: Sequence[ResultIdentity] | None = None,
    on_plan: Callable[[Sequence[ResultIdentity]], None] | None = None,
    on_result: Callable[[BenchmarkResult], None] | None = None,
    save_results: bool = False,
    force: bool = True,
) -> Sequence[BenchmarkResult]:
    """Run an explicit local generative benchmark.

    Returns:
        Results produced by the public benchmark call.
    """
    return benchmarker.benchmark(
        model=model,
        dataset=[dataset_config],
        progress_bar=False,
        save_results=save_results,
        force=force,
        generative_type=GenerativeType.INSTRUCTION_TUNED,
        few_shot=ShotMode.AUTO,
        completed_identities=completed_identities,
        on_plan=on_plan,
        on_result=on_result,
    )


def test_completed_model_does_not_skip_other_models(
    benchmarker: tuple[Benchmarker, list[FakeModel]], dataset_config: DatasetConfig
) -> None:
    """Explicit completion applies to its model rather than other models."""
    runner, _ = benchmarker
    completed = ResultIdentity(
        model="model-a",
        dataset=dataset_config.name,
        validation_split=True,
        few_shot=True,
    )

    results = run_benchmark(
        runner,
        dataset_config,
        model=["model-a", "model-b"],
        completed_identities=[completed],
    )

    assert {result.identity.model for result in results} == {"model-a", "model-b"}
    assert sum(result.identity.model == "model-a" for result in results) == 1
    assert sum(result.identity.model == "model-b" for result in results) == 2


@pytest.mark.parametrize("hook", ["plan", "result"])
def test_hook_errors_propagate_after_model_cleanup(
    benchmarker: tuple[Benchmarker, list[FakeModel]],
    dataset_config: DatasetConfig,
    hook: str,
) -> None:
    """Hook failures propagate and still release the loaded model."""
    runner, models = benchmarker

    def fail(value: object) -> None:
        """Raise the expected hook error.

        Raises:
            RuntimeError: Always, to simulate a failing user hook.
        """
        raise RuntimeError("hook failed")

    callback: Callable[..., None] = fail
    with pytest.raises(RuntimeError, match="hook failed"):
        if hook == "plan":
            run_benchmark(runner, dataset_config, on_plan=callback)
        else:
            run_benchmark(runner, dataset_config, on_result=callback)

    assert models and all(model.closed for model in models)


def test_plan_and_results_expose_matching_identities(
    benchmarker: tuple[Benchmarker, list[FakeModel]], dataset_config: DatasetConfig
) -> None:
    """Planned identities match result identities, with completed work retained."""
    runner, _ = benchmarker
    completed = ResultIdentity(
        model="model-a",
        dataset=dataset_config.name,
        validation_split=True,
        few_shot=True,
    )
    planned: list[ResultIdentity] = []
    reported: list[BenchmarkResult] = []

    results = run_benchmark(
        runner,
        dataset_config,
        completed_identities=[completed],
        on_plan=planned.extend,
        on_result=reported.append,
    )

    assert completed in planned
    assert {result.identity for result in reported} == {
        result.identity for result in results
    }
    assert all(result.identity != completed for result in reported)


def test_rejects_non_identity_completed_values(
    benchmarker: tuple[Benchmarker, list[FakeModel]], dataset_config: DatasetConfig
) -> None:
    """The public call rejects serialized values instead of typed identities."""
    runner, _ = benchmarker

    with pytest.raises(TypeError):
        run_benchmark(
            runner,
            dataset_config,
            completed_identities=cast(list[ResultIdentity], ['{"model":"x"}']),
        )


def test_revision_and_parameter_are_part_of_result_identity(
    benchmarker: tuple[Benchmarker, list[FakeModel]], dataset_config: DatasetConfig
) -> None:
    """Qualified model names in input are reflected in emitted identities."""
    runner, _ = benchmarker

    results = run_benchmark(runner, dataset_config, model="model-a@revision-x#adapter")

    assert results
    assert {result.identity.model for result in results} == {
        "model-a@revision-x#adapter"
    }
