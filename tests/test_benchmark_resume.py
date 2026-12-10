"""Public-interface tests for resuming benchmark evaluations."""

from collections.abc import Callable, Generator, Sequence
from copy import copy, deepcopy
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
from click.testing import CliRunner
from huggingface_hub import HfApi

import euroeval.benchmarker as benchmarker_module
from euroeval.benchmarker import Benchmarker
from euroeval.cli import benchmark
from euroeval.data_models import (
    BenchmarkConfig,
    BenchmarkResult,
    DatasetConfig,
    ModelConfig,
    ResultIdentity,
)
from euroeval.enums import GenerativeType, InferenceBackend, ModelType, ShotMode
from euroeval.result_cache import get_record
from euroeval.tasks import CONTAMINATION_DETECTION


class FakeModel:
    """Small model adapter for exercising benchmark orchestration."""

    generative_type = GenerativeType.INSTRUCTION_TUNED
    num_params = 1
    model_max_length = 512
    vocab_size = 128
    benchmark_config: object | None = None

    def __init__(self, generative_type: GenerativeType) -> None:
        """Initialise model resource state.

        Args:
            generative_type: Generative type determined at model load time.
        """
        self.generative_type = generative_type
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
            inference_backend=InferenceBackend.VLLM,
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
        config = cast(BenchmarkConfig, kwargs["benchmark_config"])
        model = FakeModel(
            generative_type=config.generative_type or GenerativeType.INSTRUCTION_TUNED
        )
        models.append(model)
        return model

    monkeypatch.setattr(HfApi, "repo_exists", lambda *args, **kwargs: False)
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
    on_plan: Callable[[Sequence[ResultIdentity]], None] | None = None,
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


@pytest.mark.parametrize(("candidate", "bpc"), [(True, False), (False, True)])
def test_canary_result_cache_is_independent_of_requested_scoring_mode(
    model_config: ModelConfig,
    benchmark_config: BenchmarkConfig,
    candidate: bool,
    bpc: bool,
) -> None:
    """Reuse a canary result with no scoring-mode metadata across research modes."""
    dataset = DatasetConfig(
        name="contamination-canary",
        task=CONTAMINATION_DETECTION,
        languages=model_config.languages,
    )
    result = BenchmarkResult(
        dataset=dataset.name,
        task=dataset.task.name,
        languages=[language.code for language in dataset.languages],
        model=f"{model_config.model_id}@{model_config.revision}",
        results={"raw": [], "total": {"test_collection_success": 100.0}},
        num_model_parameters=1,
        max_sequence_length=512,
        vocabulary_size=128,
        merge=False,
        generative=True,
        generative_type=GenerativeType.BASE.value,
        few_shot=None,
        validation_split=None,
    )
    assert (
        get_record(
            model_config=model_config,
            dataset_config=dataset,
            benchmark_config=replace(
                benchmark_config,
                use_candidate_loglikelihood=candidate,
                use_bits_per_character=bpc,
            ),
            benchmark_results=[result],
            shot_mode=ShotMode.ZERO_SHOT,
        )
        == result
    )


def test_candidate_loglikelihood_cli_emits_research_record(
    benchmarker: tuple[Benchmarker, list[FakeModel]],
) -> None:
    """Use the CLI flag to opt into a research result for a known dataset.

    Args:
        benchmarker: Runner fixture providing offline model and metric adapters.
    """
    cli = CliRunner()
    response = cli.invoke(
        benchmark,
        [
            "--model",
            "model-a",
            "--dataset",
            "angry-tweets",
            "--generative-type",
            "base",
            "--use-candidate-loglikelihood",
        ],
    )
    assert response.exit_code == 0, response.exception
    (record,) = benchmarker[0].benchmark_results
    assert record.dataset == "angry-tweets"
    assert record.use_candidate_loglikelihood


def test_candidate_mode_plan_resume_and_local_serialisation(
    benchmarker: tuple[Benchmarker, list[FakeModel]],
    dataset_config: DatasetConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep default, candidate and BPC records distinct and keep canary default.

    Args:
        benchmarker: Runner with local model and evaluation dependencies.
        dataset_config: An ordinary classification dataset configuration.
        monkeypatch: Fixture for simulating an unavailable private canary corpus.
    """

    def missing_corpus(**kwargs: object) -> None:
        """Represent the absent private corpus without a network request.

        Args:
            **kwargs: Canary corpus settings.

        Raises:
            FileNotFoundError: The fixture does not have a private corpus.
        """
        raise FileNotFoundError("No fixture corpus")

    monkeypatch.setattr(benchmarker_module, "load_canary_prompts", missing_corpus)
    runner = Benchmarker(
        dataset=dataset_config,
        save_results=True,
        progress_bar=False,
        use_candidate_loglikelihood=True,
        generative_type=GenerativeType.BASE,
        few_shot=True,
    )
    (default,) = runner.benchmark(model="model-a", use_candidate_loglikelihood=False)
    (bpc,) = runner.benchmark(
        model="model-a", use_candidate_loglikelihood=False, use_bits_per_character=True
    )
    assert default.use_bits_per_character is False
    assert bpc.use_bits_per_character is True
    canary = DatasetConfig(
        name="test-canary",
        task=CONTAMINATION_DETECTION,
        languages=dataset_config.languages,
    )
    plan: list[ResultIdentity] = []
    emitted: list[BenchmarkResult] = []
    results = runner.benchmark(
        model="model-a",
        dataset=[dataset_config, canary],
        language="da",
        completed_identities=[default.identity],
        on_plan=plan.extend,
        on_result=emitted.append,
    )
    assert plan == [record.identity for record in emitted]
    assert len(results) == 2
    candidate = next(
        record for record in results if record.dataset == dataset_config.name
    )
    auxiliary = next(record for record in results if record is not candidate)
    assert candidate.identity != default.identity
    assert candidate.identity.use_candidate_loglikelihood
    assert not auxiliary.identity.use_candidate_loglikelihood
    assert auxiliary.identity.few_shot is None
    assert auxiliary.identity.validation_split is None
    assert any(
        record.identity == candidate.identity for record in runner.benchmark_results
    )
    assert (
        BenchmarkResult.from_eee_dict(candidate.to_eee_dict()).identity
        == candidate.identity
    )
    assert not BenchmarkResult.from_eee_dict(
        default.to_eee_dict()
    ).use_candidate_loglikelihood
    for malformed in (None, 1, "yes"):
        invalid = deepcopy(candidate.to_eee_dict())
        details = cast(dict, cast(dict, invalid["eval_library"])["additional_details"])
        details["use_candidate_loglikelihood"] = malformed
        with pytest.raises(ValueError):
            BenchmarkResult.from_eee_dict(invalid)

    assert (
        runner.benchmark(
            model="model-a", force=True, completed_identities=[candidate.identity]
        )
        == []
    )
    cached: list[BenchmarkResult] = []
    assert [
        record.identity
        for record in runner.benchmark(model="model-a", on_result=cached.append)
    ] == [candidate.identity]
    assert cached == []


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


@pytest.mark.parametrize(
    "nested_details", [{}, {"use_candidate_loglikelihood": "false"}]
)
def test_eee_import_rejects_misplaced_candidate_marker(nested_details: dict) -> None:
    """A misplaced research marker cannot be silently imported as a default result."""
    with pytest.raises(ValueError, match="candidate log-likelihood"):
        BenchmarkResult.from_eee_dict(
            {
                "eval_library": {"additional_details": nested_details},
                "use_candidate_loglikelihood": True,
            }
        )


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
