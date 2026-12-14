"""Public-interface tests for resuming benchmark evaluations."""

from collections.abc import Callable, Generator, Iterable, Sequence
from copy import copy
from dataclasses import replace
from functools import partial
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
from euroeval.exceptions import HuggingFaceHubDown, InvalidBenchmark, InvalidModel
from euroeval.tasks import CONTAMINATION_DETECTION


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
        """Return the supplied datasets unchanged.

        Args:
            datasets:
                Datasets passed to the model for preparation.
            task:
                Evaluation task.

        Returns:
            The supplied datasets.
        """
        return datasets

    def update_dataset_config(self, dataset_config: DatasetConfig) -> None:
        """Accept a dataset configuration without model-specific work.

        Args:
            dataset_config:
                Dataset configuration selected for evaluation.
        """


@pytest.fixture
def benchmarker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, model_config: ModelConfig
) -> Generator[tuple[Benchmarker, list[FakeModel]], None, None]:
    """Provide a benchmarker whose external model and metric work is lightweight.

    Args:
        monkeypatch:
            Pytest fixture replacing external execution dependencies.
        tmp_path:
            Isolated working directory for result caching.
        model_config:
            Base model configuration.

    Yields:
        A benchmarker and the fake models it loads.
    """
    monkeypatch.chdir(tmp_path)
    models: list[FakeModel] = []

    def resolve_model(model_id: str, **kwargs: object) -> ModelConfig:
        """Return a deterministic local model configuration.

        Args:
            model_id:
                Model name, optionally qualified by revision and parameter.
            **kwargs:
                Benchmark configuration supplied by model discovery.

        Returns:
            Configuration for the requested model.
        """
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

        Args:
            **kwargs:
                Model, dataset and benchmark configurations.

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
    """A result cache hit is returned, but not announced as newly completed.

    Args:
        benchmarker:
            Runner with a local execution adapter.
        dataset_config:
            Dataset configuration to evaluate.
    """
    runner, _ = benchmarker
    runner = Benchmarker(progress_bar=False, save_results=True, force=False)
    runner.results_path = Path("cached-results.jsonl")
    first = run_benchmark(runner, dataset_config, save_results=True, force=False)
    calls: list[BenchmarkResult] = []
    planned: list[ResultIdentity] = []

    cached = runner.benchmark(
        model="model-a",
        dataset=[dataset_config],
        progress_bar=False,
        force=False,
        generative_type=GenerativeType.INSTRUCTION_TUNED,
        few_shot=ShotMode.AUTO,
        on_result=calls.append,
        on_plan=planned.extend,
    )

    assert planned == []
    assert first
    assert {item.identity for item in cached} == {item.identity for item in first}
    assert calls == []


def run_benchmark(
    benchmarker: Benchmarker,
    dataset_config: DatasetConfig,
    model: str | Sequence[str] = "model-a",
    completed_identities: Sequence[ResultIdentity] | None = None,
    on_plan: Callable[[Sequence[ResultIdentity]], Iterable[ResultIdentity] | None]
    | None = None,
    on_result: Callable[[BenchmarkResult], None] | None = None,
    save_results: bool = False,
    force: bool = True,
) -> Sequence[BenchmarkResult]:
    """Run an explicit local generative benchmark.

    Args:
        benchmarker:
            Public benchmark runner.
        dataset_config:
            Explicit dataset configuration to evaluate.
        model:
            Model name or names.
        completed_identities:
            Already completed evaluations to omit.
        on_plan:
            Optional hook receiving applicable identities.
        on_result:
            Optional hook receiving new results.
        save_results:
            Whether to persist results to the normal result cache.
        force:
            Whether to bypass existing cached results.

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


def test_canary_plan_matches_results_and_completed_identity_skips_it(
    benchmarker: tuple[Benchmarker, list[FakeModel]],
    dataset_config: DatasetConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Canary identities use their emitted name and absent split/shot flags.

    Args:
        benchmarker:
            Runner with a local execution adapter.
        dataset_config:
            Configuration supplying the evaluated language.
        monkeypatch:
            Pytest fixture replacing the private corpus provider.
    """
    runner, _ = benchmarker
    canary = DatasetConfig(
        task=CONTAMINATION_DETECTION,
        languages=dataset_config.languages,
        name="custom-canary",
    )

    def missing_corpus(**kwargs: object) -> None:
        """Model an unavailable private corpus without accessing the network.

        Args:
            **kwargs:
                Cache settings passed to the corpus provider.

        Raises:
            FileNotFoundError:
                The fixture deliberately has no private corpus.
        """
        raise FileNotFoundError("No fixture corpus")

    monkeypatch.setattr(benchmarker_module, "load_canary_prompts", missing_corpus)
    planned: list[ResultIdentity] = []
    reported: list[BenchmarkResult] = []
    results = runner.benchmark(
        model="model-a@revision-x#adapter",
        dataset=[canary],
        language="da",
        few_shot=ShotMode.AUTO,
        generative_type=GenerativeType.INSTRUCTION_TUNED,
        force=True,
        on_plan=planned.extend,
        on_result=reported.append,
    )
    expected = ResultIdentity(
        model="model-a@revision-x#adapter",
        dataset="contamination-canary-da",
        validation_split=None,
        few_shot=None,
    )
    assert planned == [expected]
    assert [result.identity for result in results] == [expected]
    assert [result.identity for result in reported] == [expected]

    resumed_plan: list[ResultIdentity] = []
    resumed_results: list[BenchmarkResult] = []
    resumed = runner.benchmark(
        model="model-a@revision-x#adapter",
        dataset=[canary],
        language="da",
        few_shot=ShotMode.AUTO,
        generative_type=GenerativeType.INSTRUCTION_TUNED,
        force=True,
        completed_identities={result.identity for result in results},
        on_plan=resumed_plan.extend,
        on_result=resumed_results.append,
    )
    assert resumed == []
    assert resumed_plan == [expected]
    assert resumed_results == []


def test_completed_model_does_not_skip_other_models(
    benchmarker: tuple[Benchmarker, list[FakeModel]], dataset_config: DatasetConfig
) -> None:
    """Explicit completion applies to its model rather than other models.

    Args:
        benchmarker:
            Runner with a local execution adapter.
        dataset_config:
            Dataset configuration shared by both models.
    """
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

    assert {result.identity for result in results} == {
        ResultIdentity(
            model=model,
            dataset=dataset_config.name,
            validation_split=True,
            few_shot=few_shot,
        )
        for model, few_shot in [
            ("model-a", False),
            ("model-b", True),
            ("model-b", False),
        ]
    }


@pytest.mark.parametrize("hook", ["plan", "result"])
def test_hook_errors_propagate_after_model_cleanup(
    benchmarker: tuple[Benchmarker, list[FakeModel]],
    dataset_config: DatasetConfig,
    hook: str,
) -> None:
    """Hook failures propagate and still release the loaded model.

    Args:
        benchmarker:
            Runner and observable model resource adapters.
        dataset_config:
            Dataset configuration to evaluate.
        hook:
            Hook that fails.
    """
    runner, models = benchmarker

    def fail(value: object) -> None:
        """Raise the expected hook error.

        Args:
            value:
                Plan or result supplied to the hook.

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


@pytest.mark.parametrize("raise_errors", [True, False])
def test_hub_outage_does_not_report_invalid_outcome(
    benchmarker: tuple[Benchmarker, list[FakeModel]],
    dataset_config: DatasetConfig,
    monkeypatch: pytest.MonkeyPatch,
    raise_errors: bool,
) -> None:
    """Keep exhausted infrastructure failures out of terminal invalid claims.

    Args:
        benchmarker: Runner and observable model resources.
        dataset_config: Dataset configuration to evaluate.
        monkeypatch: Pytest fixture replacing Hub access and retry delays.
        raise_errors: Whether exhausted benchmark failures are raised.
    """
    runner, models = benchmarker
    outage = HuggingFaceHubDown()
    invalid: list[ResultIdentity] = []

    def unavailable(**kwargs: object) -> list[object]:
        """Model a dataset provider that remains unavailable across retries.

        Args:
            **kwargs: Dataset loading settings.

        """
        raise outage

    monkeypatch.setattr(benchmarker_module, "load_data", unavailable)
    monkeypatch.setattr(benchmarker_module, "sleep", lambda seconds: None)
    evaluate = partial(
        runner.benchmark,
        model="model-a",
        dataset=[dataset_config],
        generative_type=GenerativeType.INSTRUCTION_TUNED,
        few_shot=ShotMode.ZERO_SHOT,
        raise_errors=raise_errors,
        on_invalid_benchmark=lambda identity, error: invalid.append(identity),
    )
    if raise_errors:
        with pytest.raises(InvalidBenchmark) as caught:
            evaluate()
        assert caught.value.__cause__ is outage
    else:
        assert evaluate() == []
    assert invalid == []
    assert models and all(model.closed for model in models)


@pytest.mark.parametrize("raise_errors", [True, False])
def test_invalid_benchmark_callback_continues_run(
    benchmarker: tuple[Benchmarker, list[FakeModel]],
    dataset_config: DatasetConfig,
    monkeypatch: pytest.MonkeyPatch,
    raise_errors: bool,
) -> None:
    """Continue after both raised and returned invalid benchmark outcomes.

    Args:
        benchmarker: Benchmark fixture.
        dataset_config: Dataset configuration used to create distinct datasets.
        monkeypatch: Pytest fixture replacing dataset loading.
        raise_errors: Whether ordinary benchmark failures are raised.
    """
    instance, models = benchmarker
    datasets = [copy(dataset_config) for _ in range(3)]
    for index, config in enumerate(datasets):
        config.name = f"dataset-{index}"
    seen: list[str] = []

    def load_dataset(**kwargs: object) -> list[object]:
        """Load supported datasets and reject an unsupported configuration.

        Args:
            **kwargs: Dataset loading settings.

        Returns:
            Empty datasets for the lightweight generation adapter.

        Raises:
            InvalidBenchmark: When the dataset configuration is unsupported.
        """
        config = cast(DatasetConfig, kwargs["dataset_config"])
        seen.append(config.name)
        if config.name == "dataset-1":
            raise InvalidBenchmark("not supported")
        return []

    monkeypatch.setattr(benchmarker_module, "load_data", load_dataset)
    invalid: list[ResultIdentity] = []
    results = instance.benchmark(
        model="model-a",
        dataset=datasets,
        generative_type=GenerativeType.INSTRUCTION_TUNED,
        few_shot=ShotMode.ZERO_SHOT,
        raise_errors=raise_errors,
        on_invalid_benchmark=lambda identity, error: invalid.append(identity),
    )

    assert seen == ["dataset-0", "dataset-1", "dataset-2"]
    assert [result.dataset for result in results] == ["dataset-0", "dataset-2"]
    assert [identity.dataset for identity in invalid] == ["dataset-1"]
    assert models and all(model.closed for model in models)


@pytest.mark.parametrize("raise_errors", [True, False])
@pytest.mark.parametrize("error_type", [RuntimeError, InvalidBenchmark, InvalidModel])
def test_invalid_hook_errors_propagate_after_cleanup(
    benchmarker: tuple[Benchmarker, list[FakeModel]],
    dataset_config: DatasetConfig,
    monkeypatch: pytest.MonkeyPatch,
    raise_errors: bool,
    error_type: type[Exception],
) -> None:
    """Do not reinterpret terminal-hook failures as further invalid claims.

    Args:
        benchmarker: Runner and observable model resources.
        dataset_config: Dataset configuration to evaluate.
        monkeypatch: Pytest fixture replacing dataset loading.
        raise_errors: Whether ordinary benchmark failures are raised.
        error_type: Failure raised by the terminal hook.
    """
    runner, models = benchmarker
    calls: list[ResultIdentity] = []
    failure = error_type("hook failed")

    def unsupported(**kwargs: object) -> list[object]:
        """Reject an unsupported dataset configuration.

        Args:
            **kwargs: Dataset loading settings.

        Raises:
            InvalidBenchmark: The dataset cannot be evaluated.
        """
        raise InvalidBenchmark("not supported")

    def fail(identity: ResultIdentity, error: InvalidBenchmark) -> None:
        """Record the terminal claim and fail its delivery.

        Args:
            identity: Evaluation identity being reported.
            error: Unsupported evaluation error.

        """
        calls.append(identity)
        raise failure

    monkeypatch.setattr(benchmarker_module, "load_data", unsupported)
    with pytest.raises(error_type) as caught:
        runner.benchmark(
            model="model-a",
            dataset=[dataset_config],
            generative_type=GenerativeType.INSTRUCTION_TUNED,
            few_shot=ShotMode.ZERO_SHOT,
            raise_errors=raise_errors,
            on_invalid_benchmark=fail,
        )
    assert caught.value is failure
    assert len(calls) == 1
    assert models and all(model.closed for model in models)


@pytest.mark.parametrize("raise_errors", [True, False])
def test_invalid_model_is_not_reported_as_invalid_benchmark(
    benchmarker: tuple[Benchmarker, list[FakeModel]],
    dataset_config: DatasetConfig,
    monkeypatch: pytest.MonkeyPatch,
    raise_errors: bool,
) -> None:
    """Model-wide failures must not become dataset-specific terminal claims.

    Args:
        benchmarker: Runner and observable model resources.
        dataset_config: Dataset configuration to evaluate.
        monkeypatch: Pytest fixture replacing generation.
        raise_errors: Whether model failures are raised.
    """
    runner, models = benchmarker
    invalid: list[ResultIdentity] = []

    def invalid_model(**kwargs: object) -> list[object]:
        """Reject generation with an invalid model.

        Args:
            **kwargs: Generation settings.

        Raises:
            InvalidModel: The model cannot generate.
        """
        raise InvalidModel("model unavailable")

    monkeypatch.setattr(benchmarker_module, "generate", invalid_model)
    evaluate = partial(
        runner.benchmark,
        model="model-a",
        dataset=[dataset_config],
        generative_type=GenerativeType.INSTRUCTION_TUNED,
        few_shot=ShotMode.ZERO_SHOT,
        raise_errors=raise_errors,
        on_invalid_benchmark=lambda identity, error: invalid.append(identity),
    )
    if raise_errors:
        with pytest.raises(InvalidModel):
            evaluate()
    else:
        assert evaluate() == []
    assert invalid == []
    assert models and all(model.closed for model in models)


def test_invalid_plan_completions_release_model(
    benchmarker: tuple[Benchmarker, list[FakeModel]], dataset_config: DatasetConfig
) -> None:
    """Invalid callback completions fail before evaluation and release resources.

    Args:
        benchmarker: Runner and observable owned resources.
        dataset_config: Dataset to plan.
    """
    runner, models = benchmarker
    reported: list[BenchmarkResult] = []
    with pytest.raises(TypeError):
        run_benchmark(
            runner,
            dataset_config,
            on_plan=lambda identities: cast(list[ResultIdentity], ["invalid"]),
            on_result=reported.append,
        )
    assert reported == []
    assert models and all(model.closed for model in models)


def test_plan_and_results_expose_matching_identities(
    benchmarker: tuple[Benchmarker, list[FakeModel]], dataset_config: DatasetConfig
) -> None:
    """Planned identities match result identities, with completed work retained.

    Args:
        benchmarker:
            Runner with a local execution adapter.
        dataset_config:
            Dataset configuration with both shot modes.
    """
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

    remaining = ResultIdentity(
        model="model-a",
        dataset=dataset_config.name,
        validation_split=True,
        few_shot=False,
    )
    assert set(planned) == {completed, remaining}
    assert [result.identity for result in reported] == [remaining]
    assert [result.identity for result in results] == [remaining]


def test_plan_callback_completions_skip_evaluation(
    benchmarker: tuple[Benchmarker, list[FakeModel]], dataset_config: DatasetConfig
) -> None:
    """Broker coverage returned by a plan hook skips only the covered identity.

    Args:
        benchmarker: Public runner with observable model resources.
        dataset_config: Dataset supporting both shot modes.
    """
    runner, models = benchmarker
    plans: list[ResultIdentity] = []
    reported: list[BenchmarkResult] = []

    def register(identities: Sequence[ResultIdentity]) -> Iterable[ResultIdentity]:
        """Report the few-shot evaluation as already covered.

        Args:
            identities: Complete applicable plan.

        Returns:
            A lazy iterable of covered evaluations.
        """
        plans.extend(identities)
        return (identity for identity in identities if identity.few_shot is True)

    results = run_benchmark(
        runner, dataset_config, on_plan=register, on_result=reported.append
    )
    remaining = {identity for identity in plans if identity.few_shot is False}
    assert len(plans) == 2
    assert remaining
    assert {result.identity for result in results} == remaining
    assert {result.identity for result in reported} == remaining
    assert models and all(model.closed for model in models)


@pytest.mark.parametrize(
    "without_validation, forced_zero_shot", [(True, False), (False, True)]
)
def test_plan_preserves_not_applicable_identity_flags(
    benchmarker: tuple[Benchmarker, list[FakeModel]],
    dataset_config: DatasetConfig,
    without_validation: bool,
    forced_zero_shot: bool,
) -> None:
    """Plan and result identities agree when split or shot flags are absent.

    Args:
        benchmarker:
            Runner with a local execution adapter.
        dataset_config:
            Base dataset configuration.
        without_validation:
            Whether the dataset has no validation split.
        forced_zero_shot:
            Whether the task always uses zero-shot evaluation.
    """
    runner, _ = benchmarker
    configured = copy(dataset_config)
    configured.val_split = None if without_validation else dataset_config.val_split
    configured.task = replace(dataset_config.task, requires_zero_shot=forced_zero_shot)
    planned: list[ResultIdentity] = []
    results = run_benchmark(runner, configured, on_plan=planned.extend)

    assert results
    assert set(planned) == {result.identity for result in results}
    assert {identity.validation_split for identity in planned} == {
        None if without_validation else True
    }
    assert {identity.few_shot for identity in planned} == (
        {None} if forced_zero_shot else {True, False}
    )


def test_rejects_non_identity_completed_values(
    benchmarker: tuple[Benchmarker, list[FakeModel]], dataset_config: DatasetConfig
) -> None:
    """The public call rejects serialised values instead of typed identities.

    Args:
        benchmarker:
            Runner with a local execution adapter.
        dataset_config:
            Dataset configuration to evaluate.
    """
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
    """Qualified model names in input are reflected in emitted identities.

    Args:
        benchmarker:
            Runner with a local execution adapter.
        dataset_config:
            Dataset configuration to evaluate.
    """
    runner, _ = benchmarker

    planned: list[ResultIdentity] = []
    results = run_benchmark(
        runner,
        dataset_config,
        model="model-a@revision-x#adapter",
        on_plan=planned.extend,
    )

    assert set(planned) == {result.identity for result in results}
    assert results
    assert {result.identity.model for result in results} == {
        "model-a@revision-x#adapter"
    }
