"""Adapter from broker leases to the existing EuroEval evaluator."""

import json
import os
import typing as t
from pathlib import Path

from euroeval.benchmarker import Benchmarker
from euroeval.data_models import BenchmarkResult, DatasetConfig, ResultIdentity
from euroeval.dataset_configs import get_all_dataset_configs
from euroeval.eee_utils import benchmark_result_to_eee_dict
from euroeval.enums import ModelType, ShotMode
from euroeval.exceptions import InvalidBenchmark
from euroeval.languages import get_all_languages, get_correct_language_codes

from .types import EEERecord, InvalidBenchmarkOutcome, Lease, canonical_json


def official_dataset_configs(language: str, model_type: str) -> list[DatasetConfig]:
    """Return official datasets for the leased language.

    The public benchmark defaults now include the canary. A worker lease without a
    canary requirement must therefore pass an explicit ordinary dataset selection to
    retain the broker's opt-in semantics.

    Args:
        language:
            Language code for the leased evaluation.
        model_type:
            Model capability used to select supported tasks.

    Returns:
        Official dataset configurations supporting the requested language.
    """
    configs = get_all_dataset_configs(
        custom_datasets_file=Path(""),
        dataset_ids=[],
        api_key=None,
        cache_dir=Path(".cache"),
        trust_remote_code=False,
        run_with_cli=False,
    )
    language_mapping = get_all_languages()
    languages = [
        language_mapping[code]
        for code in get_correct_language_codes(language_codes=language)
    ]
    selected_type = ModelType(model_type)
    return [
        config
        for config in configs.values()
        if not config.unofficial
        and any(item in languages for item in config.languages)
        and selected_type in config.allowed_model_types
        and selected_type.supports_task_group(task_group=config.task.task_group)
    ]


class Evaluator(t.Protocol):
    """Protocol implemented by concrete evaluation runners."""

    def evaluate(
        self,
        lease: Lease,
        output_path: Path,
        *,
        on_plan: t.Callable[[t.Sequence[str]], t.Sequence[ResultIdentity] | None]
        | None = None,
        on_result: t.Callable[[EEERecord], None] | None = None,
        on_invalid_benchmark: t.Callable[[InvalidBenchmarkOutcome], None] | None = None,
        completed_identities: set[str] | None = None,
    ) -> list[EEERecord]:
        """Evaluate one language and write isolated JSONL output.

        Args:
            lease:
                Broker-issued evaluation lease.
            output_path:
                JSONL output path.
            on_plan (optional):
                Receives the complete applicable identity plan.
            on_result (optional):
                Receives each durably written result.
            on_invalid_benchmark (optional):
                Receives invalid ordinary evaluations, never canary failures.
            completed_identities (optional):
                Previously completed suffixes to omit from evaluation.

        Returns:
            Records written to the output path.
        """
        ...


class EuroEvalEvaluator(Evaluator):
    """Use ``Benchmarker`` without changing the EuroEval package."""

    def __init__(
        self,
        cache_dir: Path,
        gpu_memory_utilisation: float = 0.8,
        progress_bar: bool = True,
    ) -> None:
        """Initialise the adapter.

        Args:
            cache_dir:
                Directory for model and dataset caches.
            gpu_memory_utilisation (optional):
                Fraction of GPU memory offered to vLLM. Defaults to 0.8.
            progress_bar (optional):
                Whether evaluation progress bars are displayed. Defaults to True.
        """
        self.cache_dir = cache_dir
        self.gpu_memory_utilisation = gpu_memory_utilisation
        self.progress_bar = progress_bar

    def evaluate(
        self,
        lease: Lease,
        output_path: Path,
        gpu_memory_utilisation: float | None = None,
        *,
        on_plan: t.Callable[[t.Sequence[str]], t.Sequence[ResultIdentity] | None]
        | None = None,
        on_result: t.Callable[[EEERecord], None] | None = None,
        on_invalid_benchmark: t.Callable[[InvalidBenchmarkOutcome], None] | None = None,
        completed_identities: set[str] | None = None,
    ) -> list[EEERecord]:
        """Run validation-only EuroEval with remote code disabled.

        Args:
            lease:
                Broker-issued evaluation lease.
            output_path:
                JSONL path to receive the isolated evaluation records.
            gpu_memory_utilisation (optional):
                Effective fraction of total GPU memory to offer vLLM. Defaults to the
                configured utilisation when omitted.
            on_plan (optional):
                Receives the complete applicable identity plan.
            on_result (optional):
                Receives each durably written result.
            on_invalid_benchmark (optional):
                Receives invalid ordinary evaluations, never canary failures.
            completed_identities (optional):
                Previously completed suffixes to omit from evaluation.

        Returns:
            EEE records produced by the evaluation.
        """
        gpu_memory_utilisation = (
            self.gpu_memory_utilisation
            if gpu_memory_utilisation is None
            else gpu_memory_utilisation
        )
        canary_required = (
            lease.contamination_canary is not None
            and lease.contamination_canary.status == "required"
        )
        datasets = official_dataset_configs(
            language=lease.language, model_type=lease.model_type
        )
        benchmarker = Benchmarker(
            progress_bar=self.progress_bar,
            save_results=False,
            task=None,
            dataset=None,
            language=lease.language,
            cache_dir=str(self.cache_dir),
            trust_remote_code=False,
            evaluate_test_split=False,
            requires_safetensors=True,
            gpu_memory_utilization=gpu_memory_utilisation,
            few_shot=ShotMode.AUTO,
            force=True,
            raise_errors=True,
            verbose=False,
        )
        records: list[EEERecord] = []
        checkpointed_results: set[int] = set()
        completed_results: set[ResultIdentity] | None = (
            set() if completed_identities is not None else None
        )
        if completed_results is not None:
            for raw in completed_identities or ():
                dataset_name, validation_split, few_shot = json.loads(raw)
                completed_results.add(
                    ResultIdentity(
                        model=lease.model_id,
                        dataset=dataset_name,
                        validation_split=validation_split,
                        few_shot=few_shot,
                    )
                )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("a", encoding="utf-8") as handle:

            def checkpoint(result: BenchmarkResult) -> None:
                if id(result) in checkpointed_results:
                    return
                checkpointed_results.add(id(result))
                record = EEERecord(
                    record_json=canonical_json(
                        benchmark_result_to_eee_dict(result=result)
                    )
                )
                handle.write(record.record_json + "\n")
                handle.flush()
                os.fsync(handle.fileno())
                records.append(record)
                if on_result is not None:
                    on_result(record)

            def report_plan(
                identities: t.Sequence[ResultIdentity],
            ) -> t.Sequence[ResultIdentity] | None:
                """Adapt public identities to the durable volunteer protocol.

                Args:
                    identities:
                        Applicable identities for the leased model.

                Returns:
                    Additional identities already completed by the broker.
                """
                if on_plan is not None:
                    return on_plan(
                        [
                            json.dumps(
                                [
                                    identity.dataset,
                                    identity.validation_split,
                                    identity.few_shot,
                                ],
                                separators=(",", ":"),
                            )
                            for identity in identities
                        ]
                    )

            def report_invalid(
                identity: ResultIdentity, error: InvalidBenchmark
            ) -> None:
                """Adapt a failed ordinary evaluation to a bounded protocol outcome.

                Args:
                    identity:
                        Identity of the evaluation that cannot produce a score.
                    error:
                        Diagnostic failure from the benchmarker.
                """
                if on_invalid_benchmark is not None:
                    on_invalid_benchmark(
                        InvalidBenchmarkOutcome(
                            identity_suffix=json.dumps(
                                [
                                    identity.dataset,
                                    identity.validation_split,
                                    identity.few_shot,
                                ],
                                ensure_ascii=False,
                                separators=(",", ":"),
                            ),
                            reason=(str(error).strip() or type(error).__name__)[:512],
                        )
                    )

            results = benchmarker.benchmark(
                model=lease.model_id,
                task=None,
                dataset=datasets,
                language=lease.language,
                progress_bar=self.progress_bar,
                save_results=False,
                trust_remote_code=False,
                evaluate_test_split=False,
                requires_safetensors=True,
                gpu_memory_utilization=gpu_memory_utilisation,
                few_shot=ShotMode.AUTO,
                force=True,
                raise_errors=True,
                completed_identities=completed_results,
                on_plan=report_plan if on_plan is not None else None,
                on_result=checkpoint,
                **(
                    {"on_invalid_benchmark": report_invalid}
                    if on_invalid_benchmark is not None
                    else {}
                ),
            )
            for result in results:
                checkpoint(result)
            if canary_required:
                canary_done = any(
                    '"contamination-detection"' in r.record_json for r in records
                )
                if not canary_done:
                    canary_results = benchmarker.benchmark(
                        model=lease.model_id,
                        task=["contamination-detection"],
                        dataset=None,
                        language=lease.language,
                        progress_bar=self.progress_bar,
                        save_results=False,
                        trust_remote_code=False,
                        evaluate_test_split=False,
                        requires_safetensors=True,
                        gpu_memory_utilization=gpu_memory_utilisation,
                        few_shot=ShotMode.AUTO,
                        force=True,
                        raise_errors=True,
                        completed_identities=completed_results,
                        on_result=checkpoint,
                    )
                    for result in canary_results:
                        checkpoint(result)
        return records
