"""Command-line interface for benchmarking."""

from pathlib import Path

import click

from .benchmarker import Benchmarker
from .constants import ATTENTION_BACKENDS
from .data_models import DatasetConfig
from .enums import Device, GenerativeType, ShotMode
from .exceptions import NeedsExtraInstalled
from .languages import get_all_languages


@click.command()
@click.option(
    "--model",
    "-m",
    required=True,
    multiple=True,
    help="The ID of the model to benchmark.",
)
@click.option(
    "--task",
    "-t",
    default=None,
    show_default=True,
    multiple=True,
    help="The dataset tasks to benchmark the model(s) on.",
)
@click.option(
    "--language",
    "-l",
    default=["all"],
    show_default=True,
    multiple=True,
    metavar="ISO 639-1 LANGUAGE CODE",
    type=click.Choice(["all"] + list(get_all_languages().keys())),
    help="""The languages to benchmark, both for models and datasets. If "all" then all
    models will be benchmarked on all datasets.""",
)
@click.option(
    "--dataset",
    default=None,
    show_default=True,
    multiple=True,
    help="""The name of the benchmark dataset. Note that this option cannot be combined
    with the `--task` or `--language` options, as it fully specifies which datasets,
    configurations and splits to benchmark.""",
)
@click.option(
    "--finetuning-batch-size",
    default="32",
    type=click.Choice(["1", "2", "4", "8", "16", "32"]),
    help="The batch size to use for finetuning.",
)
@click.option(
    "--progress-bar/--no-progress-bar",
    default=True,
    show_default=True,
    help="Whether to show a progress bar.",
)
@click.option(
    "--raise-errors/--no-raise-errors",
    default=False,
    show_default=True,
    help="Whether to raise errors instead of skipping the evaluation.",
)
@click.option(
    "--verbose/--no-verbose",
    "-v/-nv",
    default=False,
    show_default=True,
    help="Whether extra input should be outputted during benchmarking",
)
@click.option(
    "--save-results/--no-save-results",
    "-s/-ns",
    default=True,
    show_default=True,
    help="Whether results should not be stored to disk.",
)
@click.option(
    "--cache-dir",
    "-c",
    default=".euroeval_cache",
    show_default=True,
    help="The directory where models are datasets are cached.",
)
@click.option(
    "--api-key",
    type=str,
    default=None,
    show_default=True,
    help="""The API key to use for a given inference API. If you are benchmarking an "
    "OpenAI model then this would be the OpenAI API key, if you are benchmarking a "
    "model on the Hugging Face inference API then this would be the Hugging Face API "
    "key, and so on.""",
)
@click.option(
    "--force/--no-force",
    "-f",
    default=False,
    show_default=True,
    help="""Whether to force evaluation of models which have already been evaluated,
    with scores lying in the 'euroeval_benchmark_results.jsonl' file.""",
)
@click.option(
    "--device",
    default=None,
    show_default=True,
    type=click.Choice([device.lower() for device in Device.__members__]),
    help="""The device to use for evaluation. If not specified then the device will be
    set automatically.""",
)
@click.option(
    "--trust-remote-code/--no-trust-remote-code",
    default=False,
    show_default=True,
    help="""Whether to trust remote code. Only set this flag if you trust the supplier
    of the model.""",
)
@click.option(
    "--clear-model-cache/--no-clear-model-cache",
    default=False,
    show_default=True,
    help="""Whether to clear the model cache after benchmarking each model. Note that
    this will only remove the model files, and not the cached model outputs (which
    don't take up a lot of disk space). This is useful when benchmarking many models,
    to avoid running out of disk space.""",
)
@click.option(
    "--evaluate-test-split/--evaluate-val-split",
    default=False,
    show_default=True,
    help="""Whether to evaluate on the test split. Encoder models always use the test
    split for final scores regardless of this option; validation is used only for early
    stopping. This option controls the split for generative models and zero-shot
    classifiers. Use validation for model development, not final evaluation.""",
)
@click.option(
    "--few-shot/--zero-shot",
    default=None,
    show_default="auto",
    help="Select few-shot or zero-shot evaluation. By default, run zero-shot and "
    "few-shot for instruction-tuned/reasoning models, zero-shot for APIs, and "
    "few-shot for base models. Only relevant if the model is generative.",
)
@click.option(
    "--num-iterations",
    default=10,
    show_default=True,
    help="""The number of times each model should be evaluated. This is only meant to
    be used for power users, and scores will not be allowed on the leaderboards if this
    is changed.""",
)
@click.option(
    "--api-base",
    default=None,
    show_default=True,
    help="The base URL for a given inference API. Only relevant if `model` refers to a "
    "model on an inference API.",
)
@click.option(
    "--tokenizer",
    default=None,
    help="Hugging Face tokenizer ID or local path for base inference models.",
)
@click.option(
    "--served-model",
    default=None,
    help="Expected model identity reported by a typed decision-model endpoint.",
)
@click.option(
    "--api-version",
    default=None,
    show_default=True,
    help="The version of the API to use. Only relevant if `model` refers to a model on "
    "an inference API.",
)
@click.option(
    "--gpu-memory-utilization",
    default=0.8,
    show_default=True,
    help="The GPU memory utilization to use for vLLM. A larger value will result in "
    "faster evaluation, but at the risk of running out of GPU memory. Only reduce this "
    "if you are running out of GPU memory. Only relevant if the model is generative.",
)
@click.option(
    "--attention-backend",
    default=None,
    show_default=True,
    type=click.Choice(ATTENTION_BACKENDS, case_sensitive=True),
    help="The attention backend to use for vLLM. Only relevant if the model is "
    "generative. If None then the attention backend will be selected automatically.",
)
@click.option(
    "--requires-safetensors",
    is_flag=True,
    help="Only allow loading models that have safetensors weights available",
    default=False,
)
@click.option(
    "--generative-type",
    type=click.Choice(["base", "instruction_tuned", "reasoning"]),
    default=None,
    show_default=True,
    help="The type of generative model. Only relevant if the model is generative. If "
    "not specified, the type will be inferred automatically.",
)
@click.option(
    "--use-bits-per-character",
    "-bpc",
    is_flag=True,
    default=False,
    show_default=True,
    help="Compute bits-per-character (BPC) on the ground-truth answer. For MCQ "
    "tasks, treats benchmark as text-to-text: bare question → full answer. "
    "Only supported for base decoder models with vLLM backend.",
)
@click.option(
    "--custom-datasets-file",
    type=click.Path(exists=False, dir_okay=False, path_type=Path),
    default="custom_datasets.py",
    show_default=True,
    help="A Python file defining custom datasets to be used in the benchmark.",
)
@click.option(
    "--download-only",
    is_flag=True,
    help="Only download the requested model weights and datasets, and exit.",
    default=False,
)
@click.option(
    "--debug/--no-debug",
    default=False,
    show_default=True,
    help="Whether to run the benchmark in debug mode. This prints out extra "
    "information and stores all outputs to the current working directory. Only "
    "relevant if the model is generative.",
)
@click.option(
    "--max-context-length",
    default=None,
    type=int,
    show_default=True,
    help="Override for the maximum context length of the model. If not specified, the "
    "value will be inferred automatically from the model.",
)
@click.option(
    "--vocabulary-size",
    default=None,
    type=int,
    show_default=True,
    help="Override for the vocabulary size of the model. If not specified, the value "
    "will be inferred automatically from the model.",
)
@click.option(
    "--num-parameters",
    default=None,
    type=int,
    show_default=True,
    help="Override for the number of parameters in the model. If not specified, the "
    "value will be inferred automatically from the model.",
)
@click.option(
    "--use-candidate-loglikelihood",
    is_flag=True,
    help="Classify by raw candidate continuation log-likelihood (research only; "
    "native vLLM base decoders, sequence or multiple-choice classification; "
    "incompatible with --use-bits-per-character).",
)
def benchmark(
    model: tuple[str],
    dataset: tuple[str | DatasetConfig],
    language: tuple[str],
    raise_errors: bool,
    task: tuple[str],
    finetuning_batch_size: str,
    progress_bar: bool,
    save_results: bool,
    cache_dir: str,
    api_key: str | None,
    force: bool,
    verbose: bool,
    device: str | None,
    trust_remote_code: bool,
    clear_model_cache: bool,
    evaluate_test_split: bool,
    few_shot: bool | None,
    num_iterations: int,
    api_base: str | None,
    served_model: str | None,
    tokenizer: str | None,
    api_version: str | None,
    gpu_memory_utilization: float,
    attention_backend: str,
    requires_safetensors: bool,
    generative_type: str | None,
    use_bits_per_character: bool,
    use_candidate_loglikelihood: bool,
    custom_datasets_file: Path,
    download_only: bool,
    debug: bool,
    max_context_length: int | None,
    vocabulary_size: int | None,
    num_parameters: int | None,
) -> None:
    """Benchmark pretrained language models on language tasks.

    Args:
        model: Model identifiers to evaluate.
        dataset (optional): Dataset configurations to evaluate.
        language: Languages to evaluate.
        raise_errors: Whether to stop on evaluation errors.
        task (optional): Tasks to evaluate.
        finetuning_batch_size: Batch size used for fine-tuning.
        progress_bar: Whether to display progress bars.
        save_results: Whether to save evaluation results.
        cache_dir: Directory used for cached files.
        api_key (optional): Inference API key.
        force: Whether to rerun completed evaluations.
        verbose: Whether to enable verbose output.
        device (optional): Compute device override.
        trust_remote_code: Whether to trust remote model code.
        clear_model_cache: Whether to clear model files after evaluation.
        evaluate_test_split: Whether to evaluate the test split.
        few_shot (optional): Whether to use few-shot evaluation.
        num_iterations: Number of evaluation iterations.
        api_base (optional): Inference API base URL.
        served_model (optional): Expected identity reported by typed endpoint.
        tokenizer (optional): Hugging Face tokenizer ID or local path.
        api_version (optional): Inference API version.
        gpu_memory_utilization: Fraction of GPU memory available to vLLM.
        attention_backend (optional): vLLM attention backend.
        requires_safetensors: Whether safetensors weights are required.
        generative_type (optional): Generative model type.
        use_bits_per_character: Whether to calculate bits-per-character scores.
        use_candidate_loglikelihood: Whether to classify by candidate log-likelihood.
        custom_datasets_file: Path to custom dataset definitions.
        download_only: Whether to download assets without evaluating.
        debug: Whether to enable debug output.
        max_context_length (optional): Model context length override.
        vocabulary_size (optional): Model vocabulary size override.
        num_parameters (optional): Model parameter count override.

    Raises:
        click.UsageError:
            If `--dataset` is combined with `--task` or with `--language`, as
            `--dataset` fully specifies which datasets, configurations and splits to
            benchmark.
        click.ClickException:
            If a selected model requires an optional extra that is not installed.
    """
    if dataset and task:
        raise click.UsageError("Only one of `--task` and `--dataset` can be specified.")
    if dataset and list(language) != ["all"]:
        raise click.UsageError(
            "Only one of `--language` and `--dataset` can be specified, as a dataset "
            "ID already selects the configurations and splits to benchmark; name a "
            "subset of the dataset to narrow the run."
        )

    benchmarker = Benchmarker(
        language=list(language),
        task=None if len(task) == 0 else list(task),
        dataset=None if len(dataset) == 0 else list(dataset),
        finetuning_batch_size=int(finetuning_batch_size),
        progress_bar=progress_bar,
        save_results=save_results,
        raise_errors=raise_errors,
        verbose=verbose,
        api_key=api_key,
        force=force,
        cache_dir=cache_dir,
        device=Device[device.upper()] if device is not None else None,
        trust_remote_code=trust_remote_code,
        clear_model_cache=clear_model_cache,
        evaluate_test_split=evaluate_test_split,
        few_shot=ShotMode.AUTO if few_shot is None else few_shot,
        num_iterations=num_iterations,
        api_base=api_base,
        api_version=api_version,
        gpu_memory_utilization=gpu_memory_utilization,
        attention_backend=attention_backend,
        generative_type=GenerativeType[generative_type.upper()]
        if generative_type
        else None,
        use_bits_per_character=use_bits_per_character,
        use_candidate_loglikelihood=use_candidate_loglikelihood,
        custom_datasets_file=custom_datasets_file,
        debug=debug,
        run_with_cli=True,
        requires_safetensors=requires_safetensors,
        download_only=download_only,
        max_context_length=max_context_length,
        vocabulary_size=vocabulary_size,
        num_parameters=num_parameters,
        tokenizer=tokenizer,
    )
    try:
        benchmarker.benchmark(model=list(model), served_model=served_model)
    except NeedsExtraInstalled as error:
        raise click.ClickException(error.message) from error


if __name__ == "__main__":
    benchmark()
