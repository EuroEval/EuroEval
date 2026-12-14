"""Class that benchmarks language models."""

import collections.abc as c
import contextlib
import datetime as dt
import logging
import os
import re
import sys
import typing as t
from dataclasses import replace
from pathlib import Path
from shutil import rmtree
from time import sleep

from huggingface_hub import snapshot_download
from torch.distributed import destroy_process_group

from .benchmark_config_factory import build_benchmark_config
from .canary_evidence import (
    CANARY_RESULT_DATASET,
    CANARY_RESULT_TASK,
    CanaryEvidence,
    collected_evidence,
    load_canary_prompts,
    status_evidence,
)
from .constants import ATTENTION_BACKENDS, GENERATIVE_PIPELINE_TAGS, ORTHOGONAL_TASKS
from .data_loading import load_data, load_raw_data
from .data_models import (
    BenchmarkConfigParams,
    BenchmarkResult,
    DatasetConfig,
    ResultIdentity,
    Task,
    get_package_version,
)
from .enums import (
    Device,
    GenerativeType,
    InferenceBackend,
    ModelType,
    ShotMode,
    TaskGroup,
)
from .exceptions import (
    HuggingFaceHubDown,
    InvalidBenchmark,
    InvalidModel,
    NeedsExtraInstalled,
)
from .finetuning import finetune
from .generation import generate
from .logging_utils import adjust_logging_level, get_pbar, log, log_once
from .metrics.bpc import bpc_metric
from .model_config import get_model_config
from .model_loading import load_model
from .result_cache import filter_existing_benchmarks
from .scores import log_scores
from .shot_modes import (
    cached_generative_type,
    coerce_shot_mode,
    create_benchmark_plan,
    resolve_shot_modes,
    result_identity_values,
)
from .speed_benchmark import benchmark_speed
from .tasks import SPEED
from .types import ShotModeRequest
from .utils import enforce_reproducibility, get_hf_token, internet_connection_available

_VERIFIED_MODEL_METADATA = {
    "convaiinnovations/laya-multilingual": {
        "commercially_licensed": True,
        "open": True,
        "trained_from_scratch": False,
    },
    "convaiinnovations/laya": {
        "commercially_licensed": True,
        "open": True,
        "trained_from_scratch": False,
    },
}


def _verified_model_metadata(model_id: str) -> dict[str, bool]:
    """Return verified metadata for explicitly recognised model repositories.

    Args:
        model_id:
            The exact Hugging Face repository ID, without revision or parameter.

    Returns:
        The known metadata fields, or an empty mapping for other models.
    """
    return _VERIFIED_MODEL_METADATA.get(model_id, {}).copy()


if t.TYPE_CHECKING:
    from .benchmark_modules import BenchmarkModule
    from .data_models import BenchmarkConfig, ModelConfig


class Benchmarker:
    """Benchmarking all the language models.

    Attributes:
        benchmark_config_default_params:
            The default parameters for the benchmark configuration.
        benchmark_config:
            The benchmark configuration.
        force:
            Whether to force evaluations of models, even if they have been benchmarked
            already.
        results_path:
            The path to the results file.
        benchmark_results:
            The benchmark results.
    """

    def __init__(
        self,
        progress_bar: bool = True,
        save_results: bool = True,
        task: "str | Task | c.Sequence[str | Task] | None" = None,
        dataset: "str | DatasetConfig | c.Sequence[str | DatasetConfig] | None" = None,
        language: str | c.Sequence[str] = "all",
        device: Device | None = None,
        finetuning_batch_size: int = 32,
        raise_errors: bool = False,
        cache_dir: str = ".euroeval_cache",
        api_key: str | None = None,
        force: bool = False,
        verbose: bool = False,
        trust_remote_code: bool = False,
        clear_model_cache: bool = False,
        evaluate_test_split: bool = False,
        few_shot: ShotModeRequest = ShotMode.AUTO,
        num_iterations: int = 10,
        api_base: str | None = None,
        api_version: str | None = None,
        gpu_memory_utilization: float = 0.8,
        attention_backend: t.Literal[
            *ATTENTION_BACKENDS  # ty: ignore[invalid-type-form]
        ]
        | None = None,
        generative_type: GenerativeType | None = None,
        use_bits_per_character: bool = False,
        custom_datasets_file: Path | str = Path("custom_datasets.py"),
        debug: bool = False,
        run_with_cli: bool = False,
        requires_safetensors: bool = False,
        download_only: bool = False,
        max_context_length: int | None = None,
        vocabulary_size: int | None = None,
        num_parameters: int | None = None,
        served_model: str | None = None,
        tokenizer: str | None = None,
    ) -> None:
        """Initialise the benchmarker.

        Args:
            progress_bar (optional):
                Whether progress bars should be shown. Defaults to True.
            save_results (optional):
                Whether to save the benchmark results to
                'euroeval_benchmark_results.jsonl'. Defaults to True.
            task (optional):
                The tasks benchmark the model(s) on. Mutually exclusive with `dataset`.
                If both `task` and `dataset` are None then all datasets will be
                benchmarked.
            dataset (optional):
                The datasets to benchmark on. Mutually exclusive with `task`. If both
                `task` and `dataset` are None then all datasets will be
                benchmarked. Note that `language` still filters the datasets a
                `dataset` names, so a `language` alongside a `dataset` narrows the run
                rather than widening it; the CLI rejects the combination.
            language (optional):
                The language codes of the languages to include, both for models and
                datasets. Set this to 'all' if all languages should be considered.
                Defaults to "all".
            device (optional):
                The device to use for benchmarking. Defaults to None.
            finetuning_batch_size (optional):
                The batch size to use when finetuning. Defaults to 32.
            raise_errors (optional):
                Whether to raise errors instead of skipping the model evaluation.
                Defaults to False.
            cache_dir (optional):
                Directory to store cached models. Defaults to '.euroeval_cache'.
            api_key (optional):
                The API key to use for a given inference API.
            force (optional):
                Whether to force evaluations of models, even if they have been
                benchmarked already. Defaults to False.
            verbose (optional):
                Whether to output additional output. This is automatically set if
                `debug` is True. Defaults to False.
            trust_remote_code (optional):
                Whether to trust remote code when loading models. Defaults to False.
            clear_model_cache (optional):
                Whether to clear the model cache after benchmarking each model.
                Defaults to False.
            evaluate_test_split (optional):
                Whether to evaluate the test split of the datasets. Defaults to False.
            few_shot (optional):
                The default shot policy. ``ShotMode.AUTO`` selects automatically,
                while True and False preserve the legacy few-shot and zero-shot
                options. Defaults to ``ShotMode.AUTO``. Only relevant if the model is
                generative.
            num_iterations (optional):
                The number of times each model should be evaluated. This is only meant
                to be used for power users, and scores will not be allowed on the
                leaderboards if this is changed. Defaults to 10.
            api_base (optional):
                The base URL for a given inference API. Only relevant if `model` refers
                to a model on an inference API. Defaults to None.
            api_version (optional):
                The version of the API to use. Defaults to None.
            gpu_memory_utilization (optional):
                The GPU memory utilization to use for vLLM. Only relevant if the model
                is generative. A larger value will result in faster evaluation, but at
                the risk of running out of GPU memory. Only reduce this if you are
                running out of GPU memory. Defaults to 0.8.
            attention_backend (optional):
                The attention backend to use for vLLM. Only relevant if the model is
                generative. If None then vLLM will automatically choose the best
                backend. Defaults to None.
            generative_type (optional):
                The type of generative model to benchmark. Only relevant if the model is
                generative. If not specified, then the type will be inferred based on
                the tags of the model. Defaults to None.
            use_bits_per_character (optional):
                Whether to compute bits-per-character (BPC) on the ground-truth answer.
                For multiple-choice tasks, treats benchmark as text-to-text with bare
                question → full answer text. Only supported for base decoder models.
                Defaults to False.
            custom_datasets_file (optional):
                Path to a Python file defining custom datasets. Defaults to
                'custom_datasets.py'.
            debug (optional):
                Whether to output debug information. Defaults to False.
            run_with_cli (optional):
                Whether the benchmarker is being run from the command-line interface.
                Defaults to False.
            requires_safetensors (optional):
                Whether to only allow models that use the safetensors format. Defaults
                to False.
            download_only (optional):
                Whether to only download models and datasets without performing any
                benchmarking. Defaults to False.
            max_context_length (optional):
                Override for the maximum context length of the model. If None, the value
                will be inferred automatically from the model. Defaults to None.
            vocabulary_size (optional):
                Override for the vocabulary size of the model. If None, the value will
                be inferred automatically from the model. Defaults to None.
            num_parameters (optional):
                Override for the number of parameters in the model. If None, the value
                will be inferred automatically from the model. Defaults to None.
            served_model (optional):
                Expected identity reported by a typed inference endpoint. Defaults to
                None.
            tokenizer (optional):
                Hugging Face tokenizer ID or local path for base inference models.

        Raises:
            ValueError:
                If both `task` and `dataset` are specified, or if `download_only` is
                True and we have no internet connection.
        """
        if task is not None and dataset is not None:
            raise ValueError("Only one of `task` and `dataset` can be specified.")

        if not internet_connection_available() and download_only:
            msg = "It appears you do not have an internet connection, but "
            if run_with_cli:
                msg += "the --download-only flag was set."
            else:
                msg += "the argument `download_only` was set to True."
            raise ValueError(msg)

        # If FULL_LOG has been set, then force verbose mode
        if os.getenv("FULL_LOG", "0") == "1":
            verbose = True

        adjust_logging_level(verbose=verbose)

        self.benchmark_config_default_params = BenchmarkConfigParams(
            task=task,
            dataset=dataset,
            progress_bar=progress_bar,
            save_results=save_results,
            language=language,
            device=device,
            finetuning_batch_size=finetuning_batch_size,
            raise_errors=raise_errors,
            cache_dir=cache_dir,
            api_key=api_key,
            api_base=api_base,
            api_version=api_version,
            trust_remote_code=trust_remote_code,
            clear_model_cache=clear_model_cache,
            evaluate_test_split=evaluate_test_split,
            few_shot=few_shot,
            num_iterations=num_iterations,
            requires_safetensors=requires_safetensors,
            download_only=download_only,
            gpu_memory_utilization=gpu_memory_utilization,
            attention_backend=attention_backend,
            generative_type=generative_type,
            use_bits_per_character=use_bits_per_character,
            custom_datasets_file=Path(custom_datasets_file),
            verbose=verbose,
            force=force,
            debug=debug,
            run_with_cli=run_with_cli,
            max_context_length=max_context_length,
            vocabulary_size=vocabulary_size,
            num_parameters=num_parameters,
            served_model=served_model,
            tokenizer=tokenizer,
        )

        self.benchmark_config = build_benchmark_config(
            benchmark_config_params=self.benchmark_config_default_params
        )

        # Initialise variable storing model lists, so we only have to fetch it once
        self._model_lists: dict[str, c.Sequence[str]] | None = None

        self.results_path = Path.cwd() / "euroeval_benchmark_results.jsonl"
        self._canary_evidence: list[CanaryEvidence] = []
        adjust_logging_level(verbose=self.benchmark_config.verbose)

    def benchmark(  # noqa: C901, PLR0912
        self,
        model: c.Sequence[str] | str,
        task: "str | Task | c.Sequence[str | Task] | None" = None,
        dataset: "str | DatasetConfig | c.Sequence[str | DatasetConfig] | None" = None,
        progress_bar: bool | None = None,
        save_results: bool | None = None,
        language: str | c.Sequence[str] | None = None,
        device: Device | None = None,
        finetuning_batch_size: int | None = None,
        raise_errors: bool | None = None,
        cache_dir: str | None = None,
        api_key: str | None = None,
        api_base: str | None = None,
        api_version: str | None = None,
        trust_remote_code: bool | None = None,
        clear_model_cache: bool | None = None,
        evaluate_test_split: bool | None = None,
        few_shot: ShotModeRequest = None,
        num_iterations: int | None = None,
        requires_safetensors: bool | None = None,
        download_only: bool | None = None,
        gpu_memory_utilization: float | None = None,
        generative_type: GenerativeType | None = None,
        use_bits_per_character: bool | None = None,
        attention_backend: t.Literal[
            *ATTENTION_BACKENDS  # ty: ignore[invalid-type-form]
        ]
        | None = None,
        custom_datasets_file: Path | str | None = None,
        force: bool | None = None,
        verbose: bool | None = None,
        debug: bool | None = None,
        max_context_length: int | None = None,
        vocabulary_size: int | None = None,
        num_parameters: int | None = None,
        served_model: str | None = None,
        tokenizer: str | None = None,
        completed_identities: c.Collection[ResultIdentity] | None = None,
        on_plan: c.Callable[
            [c.Sequence[ResultIdentity]], c.Iterable[ResultIdentity] | None
        ]
        | None = None,
        on_result: c.Callable[[BenchmarkResult], None] | None = None,
        on_invalid_benchmark: c.Callable[[ResultIdentity, InvalidBenchmark], None]
        | None = None,
    ) -> c.Sequence[BenchmarkResult]:
        """Benchmarks models on datasets.

        Args:
            model:
                The full Hugging Face Hub path(s) to the pretrained transformer model.
                The specific model version to use can be added after the suffix '@':
                "model@v1.0.0". It can be a branch name, a tag name, or a commit id,
                and defaults to the latest version if not specified.
            task (optional):
                The tasks benchmark the model(s) on. Mutually exclusive with `dataset`.
                If both `task` and `dataset` are None then all datasets will be
                benchmarked. Defaults to None.
            dataset (optional):
                The datasets to benchmark on. Mutually exclusive with `task`. If both
                `task` and `dataset` are None then all datasets will be benchmarked.
                Defaults to None.
            progress_bar (optional):
                Whether progress bars should be shown. Defaults to the value specified
                when initialising the benchmarker.
            save_results (optional):
                Whether to save the benchmark results to
                'euroeval_benchmark_results.jsonl'. Defaults to the value specified
                when initialising the benchmarker.
            language (optional):
                The language codes of the languages to include, both for models and
                datasets. Here 'no' means both Bokmål (nb) and Nynorsk (nn).
                Set this to 'all' if all languages should be considered.
                Defaults to the value specified when initialising the benchmarker.
            device (optional):
                The device to use for benchmarking. Defaults to the value specified when
                initialising the benchmarker.
            finetuning_batch_size (optional):
                The batch size to use for finetuning. Defaults to the value specified
                when initialising the benchmarker.
            raise_errors (optional):
                Whether to raise errors instead of skipping the model evaluation.
            cache_dir (optional):
                Directory to store cached models. Defaults to the value specified when
                initialising the benchmarker.
            api_key (optional):
                The API key to use for a given inference server. Defaults to the value
                specified when initialising the benchmarker.
            api_base (optional):
                The base URL for a given inference API. Only relevant if `model` refers
                to a model on an inference API. Defaults to the value specified when
                initialising the benchmarker.
            api_version (optional):
                The version of the API to use. Defaults to the value specified when
                initialising the benchmarker.
            trust_remote_code (optional):
                Whether to trust remote code when loading models. Defaults to the value
                specified when initialising the benchmarker.
            clear_model_cache (optional):
                Whether to clear the model cache after benchmarking each model. Defaults
                to the value specified when initialising the benchmarker.
            evaluate_test_split (optional):
                Whether to evaluate the test split of the datasets. Encoder models
                always use test for final scores, while validation is used for early
                stopping. Other model types use the configured value.
            few_shot (optional):
                The per-call shot policy. True and False select one concrete mode;
                ``ShotMode.AUTO`` explicitly selects automatic planning. ``None``
                inherits the initialiser's setting and is not an AUTO override.
            served_model (optional):
                Expected served model ID for a typed decision endpoint.
            tokenizer (optional):
                Hugging Face tokenizer ID or local path for base inference models.
            completed_identities (optional):
                Collection of ``ResultIdentity`` objects to skip because the caller
                has already completed those evaluations. Match includes the model,
                dataset, split and shot mode. This does not load previous results;
                use ``result.identity`` to collect identities from ``on_result``.
                Defaults to None, with no additional evaluations skipped.
            on_plan (optional):
                User-supplied hook called once for each planned model, before any
                new evaluations run. Receives a sequence of ``ResultIdentity``
                objects describing applicable dataset-and-shot-mode evaluations.
                Normal result-cache filtering has already happened, and the model
                may already be loaded. Identities in ``completed_identities`` are
                still included, so resumed progress can retain its original total.
                Defaults to None, with no hook called. Exceptions from the hook
                propagate and stop the benchmark after model resource cleanup.
                The hook may return additional completed identities to skip before
                evaluation; returning None leaves completion unchanged.
            on_invalid_benchmark (optional):
                Called for an InvalidBenchmark outcome with its planned identity and
                exception. If supplied, invalid outcomes do not stop strict runs.
            on_result (optional):
                User-supplied hook called immediately after each new evaluation
                completes. Receives its ``BenchmarkResult``, including its
                ``identity`` property. An evaluation is one dataset in one shot
                mode, not one sample or the whole benchmark. Includes canary
                results, but does not replay cached or explicitly skipped results.
                Defaults to None, with no hook called. Exceptions from the hook
                propagate and stop the benchmark after model resource cleanup.
            num_iterations (optional):
                The number of times each model should be evaluated. This is only meant
                to be used for power users, and scores will not be allowed on the
                leaderboards if this is changed. Defaults to the value specified when
                initialising the benchmarker.
            requires_safetensors (optional):
                Whether to only allow models that use the safetensors format. Defaults
                to the value specified when initialising the benchmarker.
            download_only (optional):
                Whether to only download the models without evaluating them. Defaults
                to the value specified when initialising the benchmarker.
            gpu_memory_utilization (optional):
                The GPU memory utilization to use for vLLM. Only relevant if the model
                is generative. A larger value will result in faster evaluation, but at
                the risk of running out of GPU memory. Only reduce this if you are
                running out of GPU memory. Defaults to the value specified when
                initialising the benchmarker.
            generative_type (optional):
                The type of generative model to benchmark. Only relevant if the model is
                generative. If not specified, then the type will be inferred based on
                the tags of the model. Defaults to the value specified when initialising
                the benchmarker.
            use_bits_per_character (optional):
                Whether to compute bits-per-character (BPC) on the ground-truth answer.
                For multiple-choice tasks, treats benchmark as text-to-text with bare
                question → full answer text. Only supported for base decoder models.
                Defaults to the value specified when initialising the benchmarker.
            attention_backend (optional):
                The attention backend to use for vLLM. Only relevant if the model is
                generative. Defaults to the value specified when initialising the
                benchmarker.
            custom_datasets_file (optional):
                Path to a Python file defining custom datasets. Defaults to the value
                specified when initialising the benchmarker.
            force (optional):
                Whether to force evaluations of models, even if they have been
                benchmarked already. Defaults to the value specified when initialising
                the benchmarker.
            verbose (optional):
                Whether to output additional output. Defaults to the value specified
                when initialising the benchmarker.
            debug (optional):
                Whether to output debug information. Defaults to the value specified
                when initialising the benchmarker.
            max_context_length (optional):
                Override for the maximum context length of the model. If None, the
                value will be inferred automatically from the model. Defaults to the
                value specified when initialising the benchmarker.
            vocabulary_size (optional):
                Override for the vocabulary size of the model. If None, the value will
                be inferred automatically from the model. Defaults to the value
                specified when initialising the benchmarker.
            num_parameters (optional):
                Override for the number of parameters in the model. If None, the value
                will be inferred automatically from the model. Defaults to the value
                specified when initialising the benchmarker.

        Returns:
            A list of benchmark results.

        Raises:
            TypeError:
                If ``completed_identities`` contains anything other than
                ``ResultIdentity`` objects.
            ValueError:
                If both `task` and `dataset` are specified.
            InvalidModel:
                If a model cannot be loaded and error raising is enabled.
            InvalidBenchmark:
                If a benchmark fails without a terminal-outcome callback, or its
                failure represents an infrastructure outage.
        """
        if task is not None and dataset is not None:
            raise ValueError("Only one of `task` and `dataset` can be specified.")
        if completed_identities is not None and any(
            not isinstance(identity, ResultIdentity)
            for identity in completed_identities
        ):
            raise TypeError("completed_identities must contain ResultIdentity objects")
        completed = set(completed_identities or ())

        # Determine verbose mode
        is_verbose = (
            verbose
            if verbose is not None
            else self.benchmark_config_default_params.verbose
        )
        effective_debug = (
            debug if debug is not None else self.benchmark_config_default_params.debug
        )
        if os.getenv("FULL_LOG", "0") == "1" or effective_debug:
            is_verbose = True

        log_once(
            "Started EuroEval run."
            if is_verbose
            else "Started EuroEval run. Run with `--verbose` for more information.",
            level=logging.INFO,
        )

        # Announce BPC mode if active
        is_bpc = (
            use_bits_per_character
            if use_bits_per_character is not None
            else self.benchmark_config_default_params.use_bits_per_character
        )
        if is_bpc:
            log_once(
                "    ↳ Running in bits-per-character (BPC) mode: every dataset will be "
                "scored by the bits-per-character of the ground-truth answer (lower is "
                "better) instead of the usual task metrics.",
                level=logging.INFO,
            )

        # Build benchmark config
        benchmark_config = self._build_benchmark_config(
            task=task,
            dataset=dataset,
            progress_bar=progress_bar,
            save_results=save_results,
            language=language,
            device=device,
            finetuning_batch_size=finetuning_batch_size,
            raise_errors=raise_errors,
            cache_dir=cache_dir,
            api_key=api_key,
            api_base=api_base,
            api_version=api_version,
            served_model=served_model,
            tokenizer=tokenizer,
            trust_remote_code=trust_remote_code,
            clear_model_cache=clear_model_cache,
            evaluate_test_split=evaluate_test_split,
            few_shot=few_shot,
            num_iterations=num_iterations,
            requires_safetensors=requires_safetensors,
            download_only=download_only,
            gpu_memory_utilization=gpu_memory_utilization,
            generative_type=generative_type,
            use_bits_per_character=use_bits_per_character,
            attention_backend=attention_backend,
            custom_datasets_file=custom_datasets_file,
            force=force,
            verbose=verbose,
            debug=debug,
            max_context_length=max_context_length,
            vocabulary_size=vocabulary_size,
            num_parameters=num_parameters,
        )

        adjust_logging_level(verbose=benchmark_config.verbose)

        if benchmark_config.clear_model_cache:
            clear_model_cache_fn(cache_dir=benchmark_config.cache_dir)

        model_ids = self._prepare_model_ids(model_id=model)
        dataset_configs = benchmark_config.datasets
        if benchmark_config.download_only and any(
            self._is_canary_dataset(config) for config in dataset_configs
        ):
            try:
                load_canary_prompts(cache_dir=benchmark_config.cache_dir)
            except Exception:  # noqa: BLE001 - ordinary downloads must continue
                log(
                    "Could not cache the private contamination-canary corpus.",
                    level=logging.WARNING,
                )

        # Fetch model configs and create mapping
        model_configs = self._fetch_model_configs(model_ids, benchmark_config)
        model_mapping = self._create_model_dataset_mapping(
            model_configs, dataset_configs
        )

        existing_results = self.benchmark_results
        current_results: list[BenchmarkResult] = []
        num_finished = 0
        num_skipped = 0
        num_errored = 0
        total_benchmarks = 0
        self._canary_evidence = []

        for model_config in model_configs:
            datasets = model_mapping[model_config]
            if not datasets:
                continue

            # Encoders use validation for early stopping, but their final reported
            # scores must always come from the published test split. Apply this
            # model-specific override before result-cache identity is computed so a
            # cached validation result cannot satisfy an encoder test evaluation.
            model_benchmark_config = benchmark_config
            if model_config.model_type is ModelType.ENCODER:
                model_benchmark_config = replace(
                    benchmark_config, evaluate_test_split=True
                )

            loaded_model: "BenchmarkModule | None" = None
            model_finished = 0
            model_skipped = 0
            model_errored = 0
            try:
                self._check_adapter_requirements(
                    model_config=model_config, benchmark_config=benchmark_config
                )
                loaded_model, pending_benchmarks, cached_results, load_error = (
                    self._prepare_pending_benchmarks(
                        model_config=model_config,
                        datasets=datasets,
                        benchmark_config=model_benchmark_config,
                        existing_results=existing_results,
                    )
                )
                current_results.extend(
                    record for record in cached_results if record not in current_results
                )
                model_name = model_config.model_id
                if model_config.revision != "main":
                    model_name += f"@{model_config.revision}"
                if model_config.param is not None:
                    model_name += f"#{model_config.param}"
                planned_identities: dict[tuple[ShotMode, str], ResultIdentity] = {}
                for mode, config in pending_benchmarks:
                    few_shot_value, validation_split = result_identity_values(
                        shot_mode=mode,
                        dataset_config=config,
                        evaluate_test_split=model_benchmark_config.evaluate_test_split,
                    )
                    dataset_name = config.name
                    if self._is_canary_dataset(config):
                        languages = model_benchmark_config.languages
                        dataset_name = (
                            f"{CANARY_RESULT_DATASET}-{languages[0].code}"
                            if len(languages) == 1
                            else CANARY_RESULT_DATASET
                        )
                        few_shot_value = None
                        validation_split = None
                    planned_identities[(mode, config.name)] = ResultIdentity(
                        model=model_name,
                        dataset=dataset_name,
                        validation_split=validation_split,
                        few_shot=few_shot_value,
                    )
                if on_plan is not None:
                    callback_completions = on_plan(
                        [
                            planned_identities[(mode, config.name)]
                            for mode, config in pending_benchmarks
                            if not (
                                loaded_model is not None
                                and model_config.model_type is ModelType.GENERATIVE
                                and not self._is_canary_dataset(config)
                                and loaded_model.generative_type
                                not in config.allowed_generative_types
                            )
                        ]
                    )
                    if callback_completions is not None:
                        additions = set(callback_completions)
                        if any(
                            not isinstance(identity, ResultIdentity)
                            for identity in additions
                        ):
                            raise TypeError(
                                "on_plan must return ResultIdentity objects"
                            )
                        completed.update(additions)
                if completed:
                    pending_benchmarks = [
                        item
                        for item in pending_benchmarks
                        if planned_identities[(item[0], item[1].name)] not in completed
                    ]
                total_benchmarks += len(pending_benchmarks)
                if load_error is not None:
                    if benchmark_config.raise_errors:
                        raise load_error
                    log(load_error.message, level=logging.ERROR)
                    model_errored += len(pending_benchmarks)
                    continue
                for pending_index, (shot_mode, dataset_config) in enumerate(
                    pending_benchmarks
                ):
                    mode_config = replace(
                        model_benchmark_config, few_shot=shot_mode is ShotMode.FEW_SHOT
                    )
                    self._update_benchmark_config_for_dataset(
                        dataset_config=dataset_config, benchmark_config=mode_config
                    )
                    if loaded_model is not None:
                        loaded_model.benchmark_config = mode_config
                    if benchmark_config.download_only:
                        self._download(
                            dataset_config=dataset_config,
                            model_config=model_config,
                            benchmark_config=mode_config,
                        )
                        model_finished += 1
                        continue
                    if self._is_canary_dataset(dataset_config):
                        try:
                            canary_result = self._benchmark_contamination_canary(
                                model_config=model_config,
                                benchmark_config=mode_config,
                                loaded_model=loaded_model,
                                current_results=current_results,
                            )
                        except InvalidModel as error:
                            if benchmark_config.raise_errors:
                                raise error
                            log(error.message, level=logging.ERROR)
                            model_errored += 1
                            break
                        current_results.append(canary_result)
                        if benchmark_config.save_results:
                            canary_result.append_to_results(
                                results_path=self.results_path
                            )
                        if on_result is not None:
                            on_result(canary_result)
                        model_finished += 1
                        continue
                    if (
                        loaded_model is not None
                        and model_config.model_type is ModelType.GENERATIVE
                        and loaded_model.generative_type
                        not in dataset_config.allowed_generative_types
                    ):
                        log(
                            "Skipping the benchmark of model "
                            f"{model_config.model_id!r} on dataset "
                            f"{dataset_config.name!r} because the model has "
                            f"generative type {loaded_model.generative_type} and the "
                            "dataset does not allow it.",
                            level=logging.DEBUG,
                        )
                        model_skipped += 1
                        continue
                    try:
                        output_or_err = self._benchmark_single(
                            model=loaded_model,
                            model_config=model_config,
                            dataset_config=dataset_config,
                            benchmark_config=mode_config,
                            num_finished_benchmarks=(
                                model_finished + model_skipped + model_errored
                            ),
                            num_total_benchmarks=len(pending_benchmarks),
                        )
                    except InvalidBenchmark as error:
                        if on_invalid_benchmark is None or isinstance(
                            error.__cause__, HuggingFaceHubDown
                        ):
                            raise
                        on_invalid_benchmark(
                            planned_identities[(shot_mode, dataset_config.name)], error
                        )
                        model_errored += 1
                        continue
                    if (
                        isinstance(output_or_err, InvalidBenchmark)
                        and on_invalid_benchmark is not None
                        and not isinstance(output_or_err.__cause__, HuggingFaceHubDown)
                    ):
                        on_invalid_benchmark(
                            planned_identities[(shot_mode, dataset_config.name)],
                            output_or_err,
                        )
                        model_errored += 1
                        continue
                    model_finished, model_skipped, model_errored, should_break = (
                        self._handle_benchmark_result(
                            result_or_error=output_or_err,
                            dataset_config=dataset_config,
                            benchmark_config=mode_config,
                            num_finished=model_finished,
                            num_skipped=model_skipped,
                            num_errored=model_errored,
                            current_results=current_results,
                            remaining_benchmarks=(
                                len(pending_benchmarks) - pending_index - 1
                            ),
                        )
                    )
                    if (
                        on_result is not None
                        and output_or_err is not None
                        and isinstance(output_or_err, BenchmarkResult)
                    ):
                        on_result(output_or_err)
                    if should_break:
                        break
            finally:
                benchmark_failed = sys.exc_info()[0] is not None
                num_finished += model_finished
                num_skipped += model_skipped
                num_errored += model_errored
                if loaded_model is not None:
                    try:
                        loaded_model.close()
                    except Exception as error:
                        cleanup_error = InvalidModel(
                            "Failed to release owned model resources for "
                            f"{model_config.model_id!r}: {error}"
                        )
                        if not benchmark_failed and benchmark_config.raise_errors:
                            raise cleanup_error from error
                        log(cleanup_error.message, level=logging.ERROR)
                loaded_model = None
                if benchmark_config.clear_model_cache:
                    clear_model_cache_fn(cache_dir=benchmark_config.cache_dir)

        if total_benchmarks == 0 and num_errored == 0:
            log(
                "No benchmarks to run, as all the selected models have already been "
                "benchmarked on all the selected datasets.",
                level=logging.INFO,
            )
            return current_results

        # Log summary
        summary = self._generate_summary_message(num_finished, num_skipped, num_errored)
        if summary:
            log(summary, level=logging.INFO)

        # Clean up process group
        with contextlib.suppress(Exception):
            destroy_process_group()

        return current_results

    def _benchmark_contamination_canary(
        self,
        *,
        model_config: "ModelConfig",
        benchmark_config: "BenchmarkConfig",
        loaded_model: "BenchmarkModule | None",
        current_results: c.Sequence[BenchmarkResult],
    ) -> BenchmarkResult:
        """Run the auxiliary contamination canary for one model.

        Args:
            model_config:
                The model configuration being evaluated.
            benchmark_config:
                The concrete benchmark configuration for the canary.
            loaded_model:
                The shared loaded model for a generative evaluation.
            current_results:
                Results produced or loaded during the current run.

        Returns:
            The auxiliary canary benchmark result.
        """
        reference_result: BenchmarkResult | None = None
        metadata_model = loaded_model
        if model_config.model_type.requires_canary_reference:
            reference_result = self._find_ordinary_result(
                model_config=model_config, results=current_results
            )
            if reference_result is None:
                metadata_model = loaded_model
                if metadata_model is None:
                    metadata_model = load_model(
                        model_config=model_config,
                        dataset_config=self._canary_metadata_dataset(
                            benchmark_config=benchmark_config
                        ),
                        benchmark_config=benchmark_config,
                    )
            self._record_contamination_canary(
                model_config=model_config,
                benchmark_config=benchmark_config,
                loaded_model=None,
            )
        else:
            self._record_contamination_canary(
                model_config=model_config,
                benchmark_config=benchmark_config,
                loaded_model=loaded_model,
            )
        return self._canary_benchmark_result(
            evidence=self._canary_evidence[-1],
            model_config=model_config,
            benchmark_config=benchmark_config,
            loaded_model=metadata_model,
            reference_result=reference_result,
        )

    def _canary_benchmark_result(
        self,
        *,
        evidence: CanaryEvidence,
        model_config: "ModelConfig",
        benchmark_config: "BenchmarkConfig",
        loaded_model: "BenchmarkModule | None" = None,
        reference_result: BenchmarkResult | None = None,
    ) -> BenchmarkResult:
        """Build the non-ranking auxiliary result carrying canary evidence.

        Args:
            evidence:
                The validated canary evidence to persist.
            model_config:
                The configuration of the evaluated model.
            benchmark_config:
                The benchmark configuration for this run.
            loaded_model (optional):
                The loaded generative model, when available.
            reference_result (optional):
                An ordinary result providing model metadata, when available.

        Returns:
            The auxiliary result for ordinary EEE persistence.

        Raises:
            ValueError:
                If neither loaded-model nor reference-result metadata is available.
        """
        if loaded_model is None and reference_result is None:
            raise ValueError("canary result requires loaded-model metadata")
        model_id = model_config.model_id
        if model_config.revision != "main":
            model_id += f"@{model_config.revision}"
        if model_config.param is not None:
            model_id += f"#{model_config.param}"
        collected = evidence.status == "collected"
        languages = [language.code for language in benchmark_config.languages]
        result_dataset = (
            f"{CANARY_RESULT_DATASET}-{languages[0]}"
            if len(languages) == 1
            else CANARY_RESULT_DATASET
        )
        if loaded_model is not None:
            num_model_parameters = loaded_model.num_params
            max_sequence_length = loaded_model.model_max_length
            vocabulary_size = loaded_model.vocab_size
        else:
            assert reference_result is not None
            num_model_parameters = reference_result.num_model_parameters
            max_sequence_length = reference_result.max_sequence_length
            vocabulary_size = reference_result.vocabulary_size
        metadata = _verified_model_metadata(model_id=model_config.model_id)
        return BenchmarkResult(
            dataset=result_dataset,
            task=CANARY_RESULT_TASK,
            languages=languages,
            model=model_id,
            results={
                "raw": [],
                "total": {"test_collection_success": 100.0 if collected else 0.0},
            },
            num_model_parameters=num_model_parameters,
            max_sequence_length=max_sequence_length,
            vocabulary_size=vocabulary_size,
            merge=model_config.merge,
            generative=model_config.model_type is ModelType.GENERATIVE,
            model_type=model_config.model_type.value,
            inference_engine=model_config.inference_backend.value,
            commercially_licensed=metadata.get("commercially_licensed"),
            open=metadata.get("open"),
            trained_from_scratch=metadata.get("trained_from_scratch"),
            generative_type=(
                loaded_model.generative_type.value
                if loaded_model is not None and loaded_model.generative_type is not None
                else (
                    reference_result.generative_type
                    if reference_result is not None
                    else None
                )
            ),
            few_shot=None,
            validation_split=None,
            release_date=model_config.release_date,
            vllm_version=(
                get_package_version("vllm")
                if model_config.inference_backend is InferenceBackend.VLLM
                else None
            ),
            litellm_version=(
                get_package_version("litellm")
                if model_config.inference_backend is InferenceBackend.LITELLM
                else None
            ),
            laya_version=(
                get_package_version("laya")
                if model_config.inference_backend is InferenceBackend.LAYA
                else None
            ),
            contamination_canary_evidence=evidence.to_dict(),
        )

    def _canary_metadata_dataset(
        self, *, benchmark_config: "BenchmarkConfig"
    ) -> DatasetConfig:
        """Build a neutral configuration for standalone canary metadata loading.

        Args:
            benchmark_config:
                The benchmark configuration used to select the model's languages.

        Returns:
            An internal, unscored configuration compatible with model loaders.
        """
        metadata_task = Task(
            name="model-metadata",
            task_group=TaskGroup.SEQUENCE_CLASSIFICATION,
            template_dict={},
            metrics=[],
            default_num_few_shot_examples=0,
            default_max_generated_tokens=1,
            # Preserve the two-output encoder head used by metadata loading.
            default_labels=["0", "1"],
        )
        return DatasetConfig(
            task=metadata_task,
            languages=benchmark_config.languages,
            name="canary-model-metadata",
            pretty_name="Canary model metadata",
            prompt_label_mapping="auto",
            unofficial=True,
        )

    def _find_ordinary_result(
        self, *, model_config: "ModelConfig", results: c.Sequence[BenchmarkResult]
    ) -> BenchmarkResult | None:
        """Find ordinary result metadata for a model in the current run.

        Args:
            model_config:
                The model configuration whose result should be found.
            results:
                Results produced or loaded during the current run.

        Returns:
            The matching ordinary result, or None if the run has no such result.
        """
        model_id = model_config.model_id
        if model_config.revision != "main":
            model_id += f"@{model_config.revision}"
        if model_config.param is not None:
            model_id += f"#{model_config.param}"
        return next(
            (
                result
                for result in reversed(results)
                if result.model == model_id and result.task != CANARY_RESULT_TASK
            ),
            None,
        )

    def _record_contamination_canary(
        self,
        *,
        model_config: "ModelConfig",
        benchmark_config: "BenchmarkConfig",
        loaded_model: "BenchmarkModule | None",
    ) -> None:
        """Collect one non-ranking canary record for the selected virtual task.

        Args:
            model_config:
                The configuration of the evaluated model.
            benchmark_config:
                The benchmark configuration for this run.
            loaded_model:
                The loaded model, if one is available.
        """
        model_type = getattr(model_config, "model_type", None)
        if model_type is not None and model_type.requires_canary_reference:
            evidence = status_evidence(
                model_id=model_config.model_id,
                requested_revision=model_config.revision,
                resolved_revision=model_config.revision,
                backend=model_config.inference_backend.value,
                status="not_applicable",
                reason="encoder",
            )
            self._store_canary_evidence(evidence)
            self._log_canary_status(evidence=evidence)
            return
        assert loaded_model is not None
        generative_type = (
            loaded_model.generative_type.value
            if loaded_model.generative_type
            else "unknown"
        )
        backend = f"{model_config.inference_backend.value}:{generative_type}"
        if any(
            item.model_id == model_config.model_id
            and item.resolved_revision == model_config.revision
            and item.backend == backend
            for item in self._canary_evidence
        ):
            return
        try:
            prompts = load_canary_prompts(cache_dir=benchmark_config.cache_dir)
        except Exception as error:  # noqa: BLE001 - ordinary benchmarks must continue
            log(
                f"Canary collection for {model_config.model_id!r} failed while loading "
                f"the corpus: {error!r}",
                level=logging.DEBUG,
            )
            evidence = status_evidence(
                model_id=model_config.model_id,
                requested_revision=model_config.revision,
                resolved_revision=model_config.revision,
                backend=backend,
                status="failed",
                reason="corpus_unavailable",
            )
            self._store_canary_evidence(evidence)
            self._log_canary_status(evidence=evidence)
            return
        try:
            completions = loaded_model.collect_canary_completions(
                prompts=[item.prompt for item in prompts]
            )
            evidence = collected_evidence(
                model_id=model_config.model_id,
                requested_revision=model_config.revision,
                resolved_revision=model_config.revision,
                backend=backend,
                prompts=prompts,
                completions=completions,
            )
        except NotImplementedError as error:
            log(
                f"Canary collection for {model_config.model_id!r} is unsupported: "
                f"{error!r}",
                level=logging.DEBUG,
            )
            evidence = status_evidence(
                model_id=model_config.model_id,
                requested_revision=model_config.revision,
                resolved_revision=model_config.revision,
                backend=backend,
                status="unsupported",
                reason="backend_unsupported",
            )
        except ValueError as error:
            log(
                f"Canary collection for {model_config.model_id!r} failed with an "
                f"incomplete generation: {error!r}",
                level=logging.DEBUG,
            )
            evidence = status_evidence(
                model_id=model_config.model_id,
                requested_revision=model_config.revision,
                resolved_revision=model_config.revision,
                backend=backend,
                status="failed",
                reason="incomplete_generation",
            )
        except Exception as error:  # noqa: BLE001 - audit failure must not change scores
            log(
                f"Canary collection for {model_config.model_id!r} failed: {error!r}",
                level=logging.DEBUG,
            )
            evidence = status_evidence(
                model_id=model_config.model_id,
                requested_revision=model_config.revision,
                resolved_revision=model_config.revision,
                backend=backend,
                status="failed",
                reason="generation_failed",
            )
        self._store_canary_evidence(evidence)
        self._log_canary_status(evidence=evidence)

    @staticmethod
    def _log_canary_status(*, evidence: CanaryEvidence) -> None:
        """Log the canary status and collection count for one model.

        Args:
            evidence:
                The canary evidence whose status is logged.
        """
        if evidence.status == "collected":
            log(
                f"Contamination canary collected for {evidence.model_id!r}: "
                f"status=collected, count={len(evidence.observations):,}.",
                level=logging.INFO,
            )
            return
        log(
            f"Contamination canary for {evidence.model_id!r}: "
            f"status={evidence.status}, reason={evidence.reason!r}.",
            level=logging.WARNING,
        )

    def _store_canary_evidence(self, evidence: CanaryEvidence) -> None:
        """Retain evidence until it is embedded in an ordinary result record.

        Args:
            evidence:
                The canary evidence to retain for persistence.
        """
        self._canary_evidence.append(evidence)

    def _benchmark_single(
        self,
        model: "BenchmarkModule | None",
        model_config: "ModelConfig",
        dataset_config: "DatasetConfig",
        benchmark_config: "BenchmarkConfig",
        num_finished_benchmarks: int,
        num_total_benchmarks: int,
    ) -> BenchmarkResult | InvalidBenchmark | InvalidModel:
        """Benchmark a single model on a single dataset.

        Args:
            model:
                The model to benchmark.
            model_config:
                The configuration of the model we are evaluating.
            dataset_config:
                The configuration of the dataset we are evaluating on.
            benchmark_config:
                The general benchmark configuration.
            num_finished_benchmarks:
                The number of benchmarks that have already been completed.
            num_total_benchmarks:
                The total number of benchmarks to be completed.

        Returns:
            The benchmark result, or an error if the benchmark was unsuccessful.

        Raises:
            RuntimeError:
                If the MPS fallback is not enabled when required.
            InvalidBenchmark:
                If the benchmark was unsuccessful.
            InvalidModel:
                If the model is invalid.
        """
        if model is not None:
            try:
                model.update_dataset_config(dataset_config=dataset_config)
            except InvalidBenchmark as e:
                return e

        hub_error: HuggingFaceHubDown | None = None
        for _ in range(num_attempts := 5):
            try:
                # Set random seeds to enforce reproducibility of the randomly
                # initialised weights
                rng = enforce_reproducibility()

                if (
                    model is None
                    or not model_config.model_type.uses_generation_pipeline
                ):
                    model = load_model(
                        model_config=model_config,
                        dataset_config=dataset_config,
                        benchmark_config=benchmark_config,
                    )
                assert model is not None

                initial_logging(
                    model_config=model_config,
                    dataset_config=dataset_config,
                    benchmark_config=benchmark_config,
                    num_finished_benchmarks=num_finished_benchmarks,
                    num_total_benchmarks=num_total_benchmarks,
                )

                result_model_metadata = None

                if dataset_config.task == SPEED:
                    scores = benchmark_speed(
                        model=model, benchmark_config=benchmark_config
                    )

                else:
                    bootstrapped_datasets = load_data(
                        rng=rng,
                        dataset_config=dataset_config,
                        benchmark_config=benchmark_config,
                        create_validation_split=(
                            not model_config.model_type.uses_generation_pipeline
                        ),
                    )
                    prepared_datasets = model.prepare_datasets(
                        datasets=bootstrapped_datasets, task=dataset_config.task
                    )
                    if model_config.model_type.uses_generation_pipeline:
                        scores = generate(
                            model=model,
                            datasets=prepared_datasets,
                            model_config=model_config,
                            dataset_config=dataset_config,
                            benchmark_config=benchmark_config,
                        )
                    else:
                        result_model_metadata = (
                            model.num_params,
                            model.model_max_length,
                            model.vocab_size,
                            model.generative_type,
                        )
                        model_holder = [model]
                        model = None
                        scores = finetune(
                            model=model_holder.pop(),
                            datasets=prepared_datasets,
                            model_config=model_config,
                            dataset_config=dataset_config,
                            benchmark_config=benchmark_config,
                        )

                results = log_scores(
                    dataset_name=dataset_config.logging_string,
                    metrics=(
                        [bpc_metric]
                        if benchmark_config.use_bits_per_character
                        else dataset_config.task.metrics
                    ),
                    scores=scores,
                    model_id=model_config.model_id,
                    model_revision=model_config.revision,
                    model_param=model_config.param,
                    bootstrap=(
                        dataset_config.bootstrap_samples
                        and dataset_config.task != SPEED
                    ),
                )

                model_id_to_be_stored = model_config.model_id
                if model_config.revision != "main":
                    model_id_to_be_stored += f"@{model_config.revision}"
                if model_config.param is not None:
                    model_id_to_be_stored += f"#{model_config.param}"

                few_shot, validation_split = result_identity_values(
                    shot_mode=benchmark_config.few_shot,
                    dataset_config=dataset_config,
                    evaluate_test_split=benchmark_config.evaluate_test_split,
                )
                metadata = _verified_model_metadata(model_id=model_config.model_id)
                if result_model_metadata is None:
                    assert model is not None
                    result_model_metadata = (
                        model.num_params,
                        model.model_max_length,
                        model.vocab_size,
                        model.generative_type,
                    )
                record = BenchmarkResult(
                    dataset=dataset_config.name,
                    task=dataset_config.task.name,
                    languages=[language.code for language in dataset_config.languages],
                    model=model_id_to_be_stored,
                    results=results,
                    num_model_parameters=result_model_metadata[0],
                    max_sequence_length=result_model_metadata[1],
                    vocabulary_size=result_model_metadata[2],
                    merge=model_config.merge,
                    generative=model_config.model_type == ModelType.GENERATIVE,
                    model_type=model_config.model_type.value,
                    inference_engine=model_config.inference_backend.value,
                    commercially_licensed=metadata.get("commercially_licensed"),
                    open=metadata.get("open"),
                    trained_from_scratch=metadata.get("trained_from_scratch"),
                    generative_type=(
                        result_model_metadata[3].value
                        if result_model_metadata[3] is not None
                        else None
                    ),
                    few_shot=few_shot,
                    validation_split=validation_split,
                    use_bits_per_character=benchmark_config.use_bits_per_character,
                    release_date=model_config.release_date,
                    vllm_version=(
                        get_package_version("vllm")
                        if model_config.inference_backend == InferenceBackend.VLLM
                        else None
                    ),
                    litellm_version=(
                        get_package_version("litellm")
                        if model_config.inference_backend == InferenceBackend.LITELLM
                        else None
                    ),
                    laya_version=(
                        get_package_version("laya")
                        if model_config.inference_backend == InferenceBackend.LAYA
                        else None
                    ),
                )
                log(f"Results:\n{results}", level=logging.DEBUG)
                return record

            except HuggingFaceHubDown as error:
                hub_error = error
                wait_time = 30
                log(
                    f"The Hugging Face Hub seems to be down. Retrying in {wait_time} "
                    "seconds.",
                    level=logging.DEBUG,
                )
                sleep(wait_time)
                continue

            except (InvalidBenchmark, InvalidModel) as e:
                # If the model ID is not valid then raise an error
                model_err_msg = "does not exist on the Hugging Face Hub"
                if benchmark_config.raise_errors and model_err_msg in str(e):
                    raise e

                # Otherwise, if the error is due to the MPS fallback not being enabled,
                # then raise an error asking the user to enable it
                elif "PYTORCH_ENABLE_MPS_FALLBACK" in str(e):
                    raise RuntimeError(
                        "The benchmark failed because the environment variable "
                        "`PYTORCH_ENABLE_MPS_FALLBACK` is not set. Please set this "
                        "environment variable to `1` and try again."
                    )

                elif benchmark_config.raise_errors:
                    raise e
                return e
        else:
            error = InvalidBenchmark(
                f"Failed to benchmark model {model_config.model_id!r} on dataset "
                f"{dataset_config.name!r} after {num_attempts} attempts."
            )
            if hub_error is not None:
                if benchmark_config.raise_errors:
                    raise error from hub_error
                error.__cause__ = hub_error
            return error

    def _build_benchmark_config(self, **params) -> "BenchmarkConfig":
        """Build benchmark configuration from parameters.

        Args:
            **params:
                Override parameters for the benchmark configuration.

        Returns:
            The benchmark configuration.
        """

        def _get_param[T](name: str, default: T) -> T:
            """Get parameter value, falling back to default if None.

            Args:
                name:
                    The parameter name.
                default:
                    The default value to return if the parameter is None.

            Returns:
                The parameter value if not None, otherwise the default value.
            """
            value = params.get(name)
            return default if value is None else value

        return build_benchmark_config(
            benchmark_config_params=BenchmarkConfigParams(
                task=_get_param("task", self.benchmark_config_default_params.task),
                dataset=_get_param(
                    "dataset", self.benchmark_config_default_params.dataset
                ),
                progress_bar=_get_param(
                    "progress_bar", self.benchmark_config_default_params.progress_bar
                ),
                save_results=_get_param(
                    "save_results", self.benchmark_config_default_params.save_results
                ),
                language=_get_param(
                    "language", self.benchmark_config_default_params.language
                ),
                device=_get_param(
                    "device", self.benchmark_config_default_params.device
                ),
                finetuning_batch_size=_get_param(
                    "finetuning_batch_size",
                    self.benchmark_config_default_params.finetuning_batch_size,
                ),
                raise_errors=_get_param(
                    "raise_errors", self.benchmark_config_default_params.raise_errors
                ),
                cache_dir=_get_param(
                    "cache_dir", self.benchmark_config_default_params.cache_dir
                ),
                api_key=_get_param(
                    "api_key", self.benchmark_config_default_params.api_key
                ),
                api_base=_get_param(
                    "api_base", self.benchmark_config_default_params.api_base
                ),
                api_version=_get_param(
                    "api_version", self.benchmark_config_default_params.api_version
                ),
                served_model=_get_param(
                    "served_model", self.benchmark_config_default_params.served_model
                ),
                tokenizer=_get_param(
                    "tokenizer", self.benchmark_config_default_params.tokenizer
                ),
                trust_remote_code=_get_param(
                    "trust_remote_code",
                    self.benchmark_config_default_params.trust_remote_code,
                ),
                clear_model_cache=_get_param(
                    "clear_model_cache",
                    self.benchmark_config_default_params.clear_model_cache,
                ),
                evaluate_test_split=_get_param(
                    "evaluate_test_split",
                    self.benchmark_config_default_params.evaluate_test_split,
                ),
                few_shot=coerce_shot_mode(
                    requested_mode=_get_param(
                        name="few_shot",
                        default=self.benchmark_config_default_params.few_shot,
                    )
                ),
                num_iterations=_get_param(
                    "num_iterations",
                    self.benchmark_config_default_params.num_iterations,
                ),
                requires_safetensors=_get_param(
                    "requires_safetensors",
                    self.benchmark_config_default_params.requires_safetensors,
                ),
                download_only=_get_param(
                    "download_only", self.benchmark_config_default_params.download_only
                ),
                gpu_memory_utilization=_get_param(
                    "gpu_memory_utilization",
                    self.benchmark_config_default_params.gpu_memory_utilization,
                ),
                generative_type=_get_param(
                    "generative_type",
                    self.benchmark_config_default_params.generative_type,
                ),
                use_bits_per_character=_get_param(
                    "use_bits_per_character",
                    self.benchmark_config_default_params.use_bits_per_character,
                ),
                attention_backend=_get_param(
                    "attention_backend",
                    self.benchmark_config_default_params.attention_backend,
                ),
                custom_datasets_file=Path(params["custom_datasets_file"])
                if params.get("custom_datasets_file")
                else self.benchmark_config_default_params.custom_datasets_file,
                force=_get_param("force", self.benchmark_config_default_params.force),
                verbose=_get_param(
                    "verbose", self.benchmark_config_default_params.verbose
                ),
                debug=_get_param("debug", self.benchmark_config_default_params.debug),
                run_with_cli=self.benchmark_config_default_params.run_with_cli,
                max_context_length=_get_param(
                    "max_context_length",
                    self.benchmark_config_default_params.max_context_length,
                ),
                vocabulary_size=_get_param(
                    "vocabulary_size",
                    self.benchmark_config_default_params.vocabulary_size,
                ),
                num_parameters=_get_param(
                    "num_parameters",
                    self.benchmark_config_default_params.num_parameters,
                ),
            )
        )

    def _check_adapter_requirements(
        self, model_config: "ModelConfig", benchmark_config: "BenchmarkConfig"
    ) -> None:
        """Check adapter model requirements.

        Args:
            model_config:
                The model configuration.
            benchmark_config:
                The benchmark configuration.

        Raises:
            InvalidModel:
                If offline benchmarking of adapter models is attempted.
        """
        if not model_config.adapter_base_model_id:
            return
        msg = (
            "If offline support is important to you, please consider opening an issue "
            "at https://github.com/EuroEval/EuroEval/issues."
        )
        if not internet_connection_available():
            raise InvalidModel(
                "Offline benchmarking of models with adapters is not currently "
                "supported. An active internet connection is required. " + msg
            )
        if benchmark_config.download_only:
            msg_full = (
                "You are using download-only mode with a model that includes an "
                "adapter. Please note that offline benchmarking of adapter models "
                "is not currently supported - an internet connection will be required "
                "during evaluation in this case. " + msg
            )
            log_once(msg_full, level=logging.WARNING)

    def _create_model_dataset_mapping(
        self,
        model_configs: list["ModelConfig"],
        dataset_configs: c.Sequence["DatasetConfig"],
    ) -> dict["ModelConfig", list["DatasetConfig"]]:
        """Create mapping from model configs to dataset configs.

        Args:
            model_configs:
                The model configurations.
            dataset_configs:
                The dataset configurations.

        Returns:
            A mapping from model configs to dataset configs.
        """
        return {
            model_config: [
                ds_config
                for ds_config in dataset_configs
                if model_config.model_type in ds_config.allowed_model_types
                and (
                    self._is_canary_dataset(ds_config)
                    or model_config.model_type.supports_task_group(
                        task_group=ds_config.task.task_group
                    )
                )
            ]
            for model_config in model_configs
        }

    def _is_canary_dataset(self, dataset_config: "DatasetConfig") -> bool:
        """Return whether a dataset config represents the virtual canary task.

        Args:
            dataset_config:
                The dataset configuration to inspect.

        Returns:
            Whether the config represents the virtual canary task.
        """
        return dataset_config.task.name == CANARY_RESULT_TASK

    def _download(
        self,
        dataset_config: "DatasetConfig",
        model_config: "ModelConfig",
        benchmark_config: "BenchmarkConfig",
    ) -> None:
        """Download data, metrics, and model for the given dataset, and model.

        Args:
            dataset_config:
                The configuration for the dataset.
            model_config:
                The configuration for the model.
            benchmark_config:
                The configuration for the benchmark.
        """
        if self._is_canary_dataset(dataset_config):
            self._download_model_only(
                model_config=model_config, benchmark_config=benchmark_config
            )
            return

        log_once(
            f"Loading data for {dataset_config.logging_string}", level=logging.INFO
        )
        dataset = load_raw_data(
            dataset_config=dataset_config,
            cache_dir=benchmark_config.cache_dir,
            api_key=benchmark_config.api_key,
        )
        del dataset

        if model_config.inference_backend is InferenceBackend.TYPESAFE:
            # Hosted models have no downloadable checkpoint; only data and metrics
            # are cached in download-only mode.
            pass
        elif model_config.model_type is ModelType.ZERO_SHOT_CLASSIFIER:
            if model_config.inference_backend is InferenceBackend.KEV:
                from .benchmark_modules.kev import (  # noqa: PLC0415
                    resolve_checkpoint_path,
                )

                resolve_checkpoint_path(
                    model_id=model_config.model_id,
                    revision=model_config.revision,
                    cache_dir=model_config.model_cache_dir,
                    token=get_hf_token(api_key=benchmark_config.api_key),
                )
            else:
                from .benchmark_modules.zero_shot_classifier import (  # noqa: PLC0415
                    _resolve_checkpoint_path,
                )

                _resolve_checkpoint_path(
                    model_id=model_config.model_id,
                    cache_dir=model_config.model_cache_dir,
                    token=get_hf_token(api_key=benchmark_config.api_key),
                )
        # Skip download if the model is a local path
        elif not Path(model_config.model_id).exists():
            # Check if model is already cached before downloading
            cache_path = Path(model_config.model_cache_dir)
            has_cached = cache_path.exists() and any(cache_path.rglob("*.safetensors"))
            if has_cached:
                log_once(
                    f"Model {model_config.model_id!r} is already cached, skipping "
                    "download.",
                    level=logging.DEBUG,
                )
            else:
                log_once(
                    f"Downloading model {model_config.model_id!r}...",
                    level=logging.INFO,
                )
                snapshot_download(
                    repo_id=model_config.model_id,
                    revision=model_config.revision,
                    cache_dir=model_config.model_cache_dir,
                    token=get_hf_token(api_key=benchmark_config.api_key),
                )

            # For adapter models, also download the base model
            if model_config.adapter_base_model_id:
                base_id = model_config.adapter_base_model_id
                log_once(
                    f"Downloading adapter base model {base_id!r}...", level=logging.INFO
                )
                snapshot_download(
                    repo_id=model_config.adapter_base_model_id,
                    revision="main",
                    cache_dir=model_config.model_cache_dir,
                    token=get_hf_token(api_key=benchmark_config.api_key),
                )
        else:
            log_once(
                f"Model {model_config.model_id!r} is a local path, skipping download",
                level=logging.INFO,
            )

        log_once(
            f"Loading metrics for the '{dataset_config.task.name}' task",
            level=logging.INFO,
        )
        for metric_name in dataset_config.task.metrics:
            log_once(f"Loading metric {metric_name.name}", level=logging.DEBUG)
            metric = metric_name.download(
                cache_dir=benchmark_config.cache_dir, dataset_config=dataset_config
            )
            del metric

    def _download_model_only(
        self, *, model_config: "ModelConfig", benchmark_config: "BenchmarkConfig"
    ) -> None:
        """Download model weights without loading virtual-task data.

        Args:
            model_config:
                The model configuration for the model to download.
            benchmark_config:
                The benchmark configuration controlling the download.
        """
        if model_config.model_type is ModelType.ZERO_SHOT_CLASSIFIER:
            if model_config.inference_backend is InferenceBackend.KEV:
                from .benchmark_modules.kev import (  # noqa: PLC0415
                    resolve_checkpoint_path,
                )

                resolve_checkpoint_path(
                    model_id=model_config.model_id,
                    revision=model_config.revision,
                    cache_dir=model_config.model_cache_dir,
                    token=get_hf_token(api_key=benchmark_config.api_key),
                )
            else:
                from .benchmark_modules.zero_shot_classifier import (  # noqa: PLC0415
                    _resolve_checkpoint_path,
                )

                _resolve_checkpoint_path(
                    model_id=model_config.model_id,
                    cache_dir=model_config.model_cache_dir,
                    token=get_hf_token(api_key=benchmark_config.api_key),
                )
            return
        if Path(model_config.model_id).exists():
            log_once(
                f"Model {model_config.model_id!r} is a local path, skipping download",
                level=logging.INFO,
            )
            return
        cache_path = Path(model_config.model_cache_dir)
        has_cached = cache_path.exists() and any(cache_path.rglob("*.safetensors"))
        if not has_cached:
            log_once(
                f"Downloading model {model_config.model_id!r}...", level=logging.INFO
            )
            snapshot_download(
                repo_id=model_config.model_id,
                revision=model_config.revision,
                cache_dir=model_config.model_cache_dir,
                token=get_hf_token(api_key=benchmark_config.api_key),
            )
        if model_config.adapter_base_model_id:
            snapshot_download(
                repo_id=model_config.adapter_base_model_id,
                revision="main",
                cache_dir=model_config.model_cache_dir,
                token=get_hf_token(api_key=benchmark_config.api_key),
            )

    def _fetch_model_configs(
        self, model_ids: c.Sequence[str], benchmark_config: "BenchmarkConfig"
    ) -> list["ModelConfig"]:
        """Fetch model configurations.

        Args:
            model_ids:
                The model IDs to fetch.
            benchmark_config:
                The benchmark configuration.

        Returns:
            A list of model configurations.

        Raises:
            The first missing-extra error if no model configuration can be loaded.
        """
        configs: list["ModelConfig"] = []
        missing_extras: list[NeedsExtraInstalled] = []
        for model_id in get_pbar(
            iterable=model_ids,
            desc="Fetching model configurations",
            disable=not benchmark_config.verbose or not benchmark_config.progress_bar,
        ):
            try:
                configs.append(
                    get_model_config(
                        model_id=model_id, benchmark_config=benchmark_config
                    )
                )
            except NeedsExtraInstalled as e:
                missing_extras.append(e)
            except InvalidModel as e:
                log(e.message, level=logging.ERROR)
        if not configs and missing_extras:
            raise missing_extras[0]
        for error in missing_extras:
            log(error.message, level=logging.ERROR)
        return configs

    def _generate_summary_message(
        self, finished: int, skipped: int, errored: int
    ) -> str | None:
        """Generate summary message.

        Args:
            finished:
                The number of finished benchmarks.
            skipped:
                The number of skipped benchmarks.
            errored:
                The number of errored benchmarks.

        Returns:
            The summary message, or None if no benchmarks were run.
        """
        parts: list[str] = []
        if finished:
            parts.append(f"completed {finished:,} benchmarks")
        if skipped:
            parts.append(f"skipped {skipped:,} benchmarks")
        if errored:
            parts.append(f"errored {errored:,} benchmarks")
        if not parts:
            return None
        parts[0] = parts[0].capitalize()
        if len(parts) > 1:
            parts[-1] = "and " + parts[-1]
        return "\n" + ", ".join(parts)

    def _handle_benchmark_result(
        self,
        result_or_error: BenchmarkResult | Exception,
        dataset_config: "DatasetConfig",
        benchmark_config: "BenchmarkConfig",
        num_finished: int,
        num_skipped: int,
        num_errored: int,
        current_results: list[BenchmarkResult],
        remaining_benchmarks: int,
    ) -> tuple[int, int, int, bool]:
        """Handle benchmark result.

        Args:
            result_or_error:
                The benchmark result or exception.
            dataset_config:
                The dataset configuration.
            benchmark_config:
                The benchmark configuration.
            num_finished:
                The number of finished benchmarks.
            num_skipped:
                The number of skipped benchmarks.
            num_errored:
                The number of errored benchmarks.
            current_results:
                The current benchmark results.
            remaining_benchmarks:
                The number of planned benchmarks after this one.

        Returns:
            A tuple of (updated finished, skipped, errored counters, break flag).

        Raises:
            The input exception if error raising is enabled for this run.
        """
        if isinstance(result_or_error, Exception) and benchmark_config.raise_errors:
            raise result_or_error
        if isinstance(result_or_error, InvalidBenchmark):
            log(result_or_error.message, level=logging.WARNING)
            if dataset_config.task.name in ORTHOGONAL_TASKS:
                num_skipped += 1
            else:
                num_errored += 1
            return num_finished, num_skipped, num_errored, False
        if isinstance(result_or_error, InvalidModel):
            log(result_or_error.message, level=logging.WARNING)
            num_errored += 1 + remaining_benchmarks
            return num_finished, num_skipped, num_errored, True
        assert isinstance(result_or_error, BenchmarkResult)
        record: BenchmarkResult = result_or_error
        current_results.append(record)
        if benchmark_config.save_results:
            record.append_to_results(results_path=self.results_path)
        num_finished += 1
        return num_finished, num_skipped, num_errored, False

    def _prepare_model_ids(self, model_id: c.Sequence[str] | str) -> c.Sequence[str]:
        """Prepare the model ID(s) to be benchmarked.

        Args:
            model_id:
                The model ID(s) of the models to benchmark.

        Returns:
            The prepared list of model IDs.
        """
        model_ids = [model_id] if isinstance(model_id, str) else model_id

        # Reorder the `model_ids` list to include the ones present in the benchmark
        # results first
        benchmarked_model_ids = [
            re.sub(r"\(.+\)", "", record.model).strip()
            for record in self.benchmark_results
        ]
        model_ids_sorted = [m_id for m_id in model_ids if m_id in benchmarked_model_ids]
        model_ids_sorted += [
            m_id for m_id in model_ids if m_id not in benchmarked_model_ids
        ]

        return [m_id.rstrip(" /") for m_id in model_ids_sorted]

    def _prepare_pending_benchmarks(
        self,
        model_config: "ModelConfig",
        datasets: c.Sequence["DatasetConfig"],
        benchmark_config: "BenchmarkConfig",
        existing_results: c.Sequence[BenchmarkResult],
    ) -> tuple[
        "BenchmarkModule | None",
        list[tuple[ShotMode, "DatasetConfig"]],
        list[BenchmarkResult],
        InvalidModel | None,
    ]:
        """Filter existing benchmarks and prepare the remaining model work.

        Args:
            model_config:
                The model configuration being evaluated.
            datasets:
                Datasets allowed for the model.
            benchmark_config:
                The general benchmark configuration.
            existing_results:
                Results already present in the local cache.

        Returns:
            The loaded model, pending benchmarks, cached results, and a model-loading
            error if loading failed.
        """
        requested_mode = coerce_shot_mode(requested_mode=benchmark_config.few_shot)
        modes = resolve_shot_modes(
            model_config=model_config,
            requested_mode=requested_mode,
            generative_type=benchmark_config.generative_type,
        )
        benchmark_plan = create_benchmark_plan(
            candidate_modes=modes[:1] if benchmark_config.download_only else modes,
            datasets=datasets,
        )
        pending_benchmarks, cached_results = filter_existing_benchmarks(
            model_config=model_config,
            benchmark_plan=benchmark_plan,
            benchmark_config=benchmark_config,
            benchmark_results=existing_results,
        )
        auto_requested = requested_mode is ShotMode.AUTO
        cached_type = (
            cached_generative_type(records=cached_results)
            if (
                auto_requested
                and benchmark_config.generative_type is None
                and model_config.model_type == ModelType.GENERATIVE
            )
            else None
        )
        resolved_type = benchmark_config.generative_type or cached_type
        if cached_type is not None:
            modes = resolve_shot_modes(
                model_config=model_config,
                requested_mode=requested_mode,
                generative_type=cached_type,
            )
            benchmark_plan = create_benchmark_plan(
                candidate_modes=modes, datasets=datasets
            )
            pending_benchmarks, cached_results = filter_existing_benchmarks(
                model_config=model_config,
                benchmark_plan=benchmark_plan,
                benchmark_config=benchmark_config,
                benchmark_results=existing_results,
            )

        needs_load = (
            model_config.model_type.uses_generation_pipeline
            and not benchmark_config.download_only
            and (
                bool(pending_benchmarks)
                or (
                    model_config.model_type == ModelType.GENERATIVE
                    and resolved_type is None
                    and auto_requested
                )
            )
        )
        if not needs_load:
            return None, pending_benchmarks, cached_results, None

        first_mode, first_dataset = (pending_benchmarks or benchmark_plan)[0]
        if self._is_canary_dataset(first_dataset):
            first_dataset = self._canary_metadata_dataset(
                benchmark_config=benchmark_config
            )
        try:
            loaded_model = load_model(
                model_config=model_config,
                dataset_config=first_dataset,
                benchmark_config=replace(
                    benchmark_config, few_shot=first_mode is ShotMode.FEW_SHOT
                ),
            )
        except InvalidModel as error:
            cached_on_error = (
                cached_results
                if pending_benchmarks or resolved_type is not None
                else []
            )
            return None, pending_benchmarks, cached_on_error, error

        actual_modes = resolve_shot_modes(
            model_config=model_config,
            requested_mode=requested_mode,
            generative_type=(
                benchmark_config.generative_type or loaded_model.generative_type
            ),
        )
        actual_plan = create_benchmark_plan(
            candidate_modes=(
                actual_modes[:1] if benchmark_config.download_only else actual_modes
            ),
            datasets=datasets,
        )
        pending_benchmarks, cached_results = filter_existing_benchmarks(
            model_config=model_config,
            benchmark_plan=actual_plan,
            benchmark_config=benchmark_config,
            benchmark_results=existing_results,
        )
        return loaded_model, pending_benchmarks, cached_results, None

    def _update_benchmark_config_for_dataset(
        self, dataset_config: "DatasetConfig", benchmark_config: "BenchmarkConfig"
    ) -> None:
        """Select the test split when a dataset has no validation split.

        Args:
            dataset_config:
                Dataset configuration for the current benchmark.
            benchmark_config:
                Benchmark configuration to update in place.
        """
        if (
            dataset_config.val_split is None
            and not benchmark_config.evaluate_test_split
        ):
            log(
                "The dataset does not have a validation split, so even though "
                "you requested evaluating the validation split (the default), "
                "we will evaluate on the test split.",
                level=logging.DEBUG,
            )
            benchmark_config.evaluate_test_split = True

    @property
    def benchmark_results(self) -> c.Sequence[BenchmarkResult]:
        """The benchmark results.

        Returns:
            A list of benchmark results.
        """
        return BenchmarkResult.from_jsonl(self.results_path)

    @property
    def canary_evidence(self) -> c.Sequence[CanaryEvidence]:
        """Model-level canary evidence from the latest benchmark call.

        Returns:
            The canary evidence collected during the most recent benchmark call.
        """
        return tuple(self._canary_evidence)


def clear_model_cache_fn(cache_dir: str) -> None:
    """Clear the model cache.

    Note that this will not remove the stored completions.

    Args:
        cache_dir:
            The path to the cache directory.
    """
    model_cache_path = Path(cache_dir) / "model_cache"
    model_cache_path.mkdir(parents=True, exist_ok=True)
    for model_dir in model_cache_path.iterdir():
        if model_dir.is_dir():
            for sub_model_dir in model_dir.iterdir():
                if sub_model_dir.is_dir():
                    rmtree(sub_model_dir, ignore_errors=True)


def initial_logging(
    model_config: "ModelConfig",
    dataset_config: "DatasetConfig",
    benchmark_config: "BenchmarkConfig",
    num_finished_benchmarks: int,
    num_total_benchmarks: int,
) -> None:
    """Initial logging at the start of the benchmarking process.

    Args:
        model_config:
            The configuration of the model we are evaluating.
        dataset_config:
            The configuration of the dataset we are evaluating on.
        benchmark_config:
            The general benchmark configuration.
        num_finished_benchmarks:
            The number of benchmarks that have already been finished.
        num_total_benchmarks:
            The total number of benchmarks to be run.
    """
    model_id = model_config.model_id
    if model_config.revision and model_config.revision != "main":
        model_id += f"@{model_config.revision}"
    if model_config.param is not None:
        model_id += f"#{model_config.param}"

    split_type = "validation" if not benchmark_config.evaluate_test_split else "test"
    if model_config.task in GENERATIVE_PIPELINE_TAGS:
        if benchmark_config.few_shot:
            eval_type = "Few-shot benchmarking"
        else:
            eval_type = "Zero-shot benchmarking"
    else:
        eval_type = "Benchmarking"

    log_once(
        f"\n{eval_type} {model_id} on the {split_type} split of "
        f"{dataset_config.logging_string} ({num_finished_benchmarks + 1}/"
        f"{num_total_benchmarks} benchmarks)...",
        prefix=f"\n[{dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]",
        level=logging.INFO,
    )

    if dataset_config.unofficial:
        log_once(
            f"Note that the {dataset_config.name!r} dataset is unofficial, "
            "meaning that the resulting evaluation will not be included in the "
            "official leaderboard.",
            level=logging.WARNING,
        )

    if benchmark_config.debug:
        log_once(
            "Running in debug mode. This will output additional information, as "
            "well as store the model outputs in the current directory after each "
            "batch. For this reason, evaluation will be slower.",
            level=logging.WARNING,
        )
