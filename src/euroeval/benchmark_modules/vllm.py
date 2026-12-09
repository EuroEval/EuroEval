"""Generative models using the vLLM inference framework."""

import collections.abc as c
import contextlib
import importlib.util
import json
import logging
import os
import re
import shutil
import sys
import typing as t
from pathlib import Path
from time import sleep

import torch
import torch.version
from huggingface_hub import snapshot_download
from pydantic import conlist, create_model
from transformers import PythonBackend, SentencePieceBackend, TokenizersBackend
from transformers.generation.configuration_utils import GenerationConfig
from transformers.models.auto.image_processing_auto import AutoImageProcessor
from transformers.models.auto.tokenization_auto import AutoTokenizer
from urllib3.exceptions import RequestError

from ..candidate_loglikelihood import (
    CANDIDATE_TASK_GROUPS,
    score_candidates,
    select_candidate_label,
)
from ..constants import (
    BPC_LOGPROBS,
    CLASSIFICATION_OUTPUT_KEY,
    CUSTOM_STOP_TOKENS,
    GENERATION_KWARGS,
    GENERATIVE_PIPELINE_TAGS,
    MAX_CONTEXT_LENGTH,
    MAX_VLLM_LOGPROBS,
    REASONING_MAX_TOKENS,
    REASONING_TOKENS,
    VLLM_BF16_MIN_CUDA_COMPUTE_CAPABILITY,
)
from ..data_models import GenerativeModelOutput, HashableDict, ModelConfig
from ..enums import (
    BatchingPreference,
    GenerativeType,
    InferenceBackend,
    ModelType,
    TaskGroup,
)
from ..exceptions import (
    InvalidBenchmark,
    InvalidModel,
    InvalidTask,
    NeedsEnvironmentVariable,
    NeedsExtraInstalled,
    NeedsSystemDependency,
)
from ..generation_utils import raise_if_wrong_params
from ..logging_utils import get_pbar, log, log_once, no_terminal_output
from ..string_utils import (
    extract_classification_label,
    find_label_logprob_start,
    split_model_id,
)
from ..tasks import LOGIC
from ..tokenisation_utils import (
    apply_chat_template,
    get_bos_token,
    get_end_of_chat_token_ids,
    get_eos_token,
    get_first_label_token_mapping,
    get_pad_token,
    has_chat_template,
    should_prompts_be_stripped,
)
from ..types import ExtractLabelsFunction, Tokeniser
from ..utils import (
    clear_memory,
    get_hf_token,
    get_min_cuda_compute_capability,
    internet_connection_available,
    resolve_model_path,
)
from .base import (
    _build_model_config_helper,
    _extract_labels_from_generation_helper,
    _lookup_model_info,
    _prepare_dataset_helper,
)
from .hf import HuggingFaceEncoderModel, load_hf_model_config

try:
    from transformers.tokenization_mistral_common import MistralCommonTokenizer
except ImportError:
    from transformers.tokenization_mistral_common import MistralCommonBackend as MCB

    MistralCommonTokenizer = MCB

if t.TYPE_CHECKING or importlib.util.find_spec("vllm") is not None:
    import vllm.config

    # MacOS/CPU installs an older version of vLLM, which doesn't have the attention
    # config
    if hasattr(vllm.config, "attention"):
        from vllm.config.attention import AttentionConfig

    from vllm import LLM, SamplingParams, TokensPrompt
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
    )
    from vllm.lora.request import LoRARequest
    from vllm.platforms import current_platform
    from vllm.sampling_params import StructuredOutputsParams

if t.TYPE_CHECKING or importlib.util.find_spec("ray") is not None:
    import ray

if t.TYPE_CHECKING:
    from datasets import DatasetDict
    from transformers.configuration_utils import PretrainedConfig
    from transformers.trainer import Trainer
    from vllm.outputs import RequestOutput

    from ..data_models import BenchmarkConfig, DatasetConfig, Task

from ..bpc_scoring import compute_bpc_scores_for_vllm_outputs

# Mapping from HuggingFace architecture names that vLLM does not recognise to their
# vLLM-compatible equivalents
_ARCHITECTURE_ALIASES: dict[str, str] = {
    "Gemma4TextForCausalLM": "Gemma4ForCausalLM",
    "BloomModel": "BloomForCausalLM",
}


_PROMPT_LOGPROB_GENERATION_TOKENS = 1


class VLLMModel(HuggingFaceEncoderModel):
    """A generative model using the vLLM inference framework."""

    fresh_model = False
    batching_preference = BatchingPreference.ALL_AT_ONCE
    high_priority = True
    allowed_params: dict[re.Pattern[str], list[str]] = {
        re.compile(r".*"): ["thinking", "no-thinking", "slow-tokenizer"],
        re.compile(r".*gpt-oss.*", flags=re.IGNORECASE): ["low", "medium", "high"],
    }

    def __init__(
        self,
        model_config: "ModelConfig",
        dataset_config: "DatasetConfig",
        benchmark_config: "BenchmarkConfig",
        log_metadata: bool = True,
    ) -> None:
        """Initialise the vLLM model.

        Args:
            model_config:
                The model configuration.
            dataset_config:
                The dataset configuration.
            benchmark_config:
                The benchmark configuration.
            log_metadata (optional):
                Whether to log the model and dataset metadata. Defaults to True.

        Raises:
            NeedsSystemDependency:
                If the CUDA Toolkit is not installed on NVIDIA hardware, or if vLLM
                would run on the CPU on macOS.
            NeedsExtraInstalled:
                If the generative extra is not installed.
            InvalidModel:
                If the generative type was None for the model.
        """
        if importlib.util.find_spec("vllm") is None:
            raise NeedsExtraInstalled(extra="generative")

        if (
            torch.cuda.is_available()
            and torch.version.hip is None
            and shutil.which("nvcc") is None
        ):
            raise NeedsSystemDependency(
                dependency="nvcc",
                instructions=(
                    "Please install the CUDA Toolkit from "
                    "https://developer.nvidia.com/cuda-downloads or ensure that NVCC "
                    "is available in your PATH."
                ),
            )

        # On macOS, vLLM uses the Apple GPU only through the vllm-metal platform
        # plugin. Without it (e.g. on Python 3.13+, or when `VLLM_PLUGINS` or
        # `VLLM_TARGET_DEVICE` disable it), vLLM silently selects its CPU platform.
        if sys.platform == "darwin" and current_platform.is_cpu():
            raise NeedsSystemDependency(
                dependency="vllm-metal",
                instructions=(
                    "On macOS, vLLM needs the vllm-metal platform plugin installed and "
                    "enabled to use the Apple GPU; without it, vLLM would evaluate on "
                    "the CPU. Install EuroEval with the `generative` extra on Python "
                    "3.12, as vllm-metal is not yet available for newer Python "
                    "versions (see https://github.com/EuroEval/EuroEval/issues/2329), "
                    "and unset `VLLM_PLUGINS` and `VLLM_TARGET_DEVICE` if they are set."
                ),
            )

        raise_if_wrong_params(
            model_config=model_config, allowed_params=self.allowed_params
        )

        # This is already set when calling `super().__init__`, but we need it to get
        # the correct value from `self.generative_type`, so we set it here as well.
        self.benchmark_config = benchmark_config
        self.model_config = model_config

        hf_model_config = load_hf_model_config(
            model_id=model_config.adapter_base_model_id or model_config.model_id,
            num_labels=0,
            id2label=HashableDict(),
            label2id=HashableDict(),
            revision=(
                model_config.revision
                if model_config.adapter_base_model_id is None
                else "main"
            ),
            model_cache_dir=model_config.model_cache_dir,
            api_key=benchmark_config.api_key,
            trust_remote_code=benchmark_config.trust_remote_code,
            run_with_cli=benchmark_config.run_with_cli,
        )
        true_max_model_len = get_true_max_model_len(hf_model_config=hf_model_config)

        tokeniser = load_tokeniser(
            model_id=model_config.model_id,
            revision=model_config.revision,
            adapter_base_model_id=model_config.adapter_base_model_id,
            trust_remote_code=benchmark_config.trust_remote_code,
            model_max_length=true_max_model_len,
            model_config=model_config,
            hf_model_config=hf_model_config,
            token=get_hf_token(api_key=benchmark_config.api_key),
        )
        self._tokeniser: Tokeniser = tokeniser

        generative_type = self.generative_type
        if (
            benchmark_config.use_candidate_loglikelihood
            and generative_type != GenerativeType.BASE
        ):
            raise InvalidModel("Candidate log-likelihood requires a base decoder")
        if generative_type is None:
            raise InvalidModel(
                f"Generative type for model {model_config.model_id!r} was None during "
                "initialisation. Please report this issue at "
                "https://github.com/EuroEval/EuroEval/issues/new."
            )

        with no_terminal_output(disable=benchmark_config.verbose):
            model = load_model(
                model_config=model_config,
                benchmark_config=benchmark_config,
                attention_backend=benchmark_config.attention_backend,
                true_max_model_len=true_max_model_len,
                generative_type=generative_type,
                tokeniser=tokeniser,
                hf_model_config=hf_model_config,
            )
        self._model: LLM = model

        # We specify `HuggingFaceEncoderModel` here instead of `VLLMModel`, as we want
        # to call the `__init__` method of the `BenchmarkModule` class.
        super(HuggingFaceEncoderModel, self).__init__(
            model_config=model_config,
            dataset_config=dataset_config,
            benchmark_config=benchmark_config,
            log_metadata=log_metadata,
        )

        self.end_of_reasoning_token = get_end_of_reasoning_token(
            model=self._model, tokeniser=self._tokeniser, model_config=model_config
        )
        if (
            benchmark_config.use_candidate_loglikelihood
            and self.generative_type != GenerativeType.BASE
        ):
            self.close()
            raise InvalidModel("Candidate log-likelihood requires a base decoder")
        self.end_of_chat_token_ids = get_end_of_chat_token_ids(
            tokeniser=self._tokeniser, generative_type=self.generative_type
        )
        self.custom_stop_tokens = get_custom_stop_tokens(
            model=self._model,
            tokeniser=self._tokeniser,
            model_id=model_config.model_id,
            generative_type=self.generative_type,
        )

        if not benchmark_config.use_candidate_loglikelihood:
            self.buffer |= dict(
                first_label_token_mapping=get_first_label_token_mapping(
                    dataset_config=self.dataset_config,
                    model_config=self.model_config,
                    tokeniser=self._tokeniser,
                    generative_type=self.generative_type,
                    log_metadata=self.log_metadata,
                )
            )
        if self.model_config.adapter_base_model_id is not None:
            if Path(self.model_config.model_id).exists():
                adapter_path = self.model_config.model_id
            else:
                adapter_path = snapshot_download(
                    repo_id=self.model_config.model_id,
                    revision=self.model_config.revision,
                    cache_dir=Path(self.model_config.model_cache_dir),
                )
            self.buffer["lora_request"] = LoRARequest(
                lora_name="adapter", lora_int_id=1, lora_path=adapter_path
            )

    def close(self) -> None:
        """Shut down this model's executor without touching unrelated engines.

        Ownership remains attached when shutdown fails so callers can retry. The
        engine can remain referenced by an exception traceback after scoring fails.
        """
        model = getattr(self, "_model", None)
        if model is not None:
            engine = getattr(model, "llm_engine", None)
            executor = getattr(engine, "engine_core", None)
            if executor is None:
                executor = getattr(engine, "model_executor", None)
            shutdown = getattr(executor, "shutdown", None)
            if shutdown is not None:
                shutdown()
            del self._model
        if hasattr(self, "_tokeniser"):
            del self._tokeniser
        if hasattr(self, "buffer"):
            self.buffer.clear()
        if model is not None:
            clear_memory()

    def __del__(self) -> None:
        """Release remaining owned resources during garbage collection."""
        with contextlib.suppress(Exception):
            self.close()

    def _score_candidate_tokens(
        self, token_ids: list[list[int]]
    ) -> c.Iterator["RequestOutput"]:
        """Request native prompt logprobs without retokenising candidate inputs.

        Args:
            token_ids: Explicit joint prompt-plus-continuation token IDs.

        Returns:
            Raw prompt responses in token sequence order.
        """
        return self._request_outputs(
            prompts=token_ids,
            sampling_params=_prompt_logprob_params(detokenize=False),
            batch_size=128,
        )

    def _request_outputs(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: "SamplingParams",
        *,
        use_progress: bool = False,
        batch_size: int | None = None,
    ) -> c.Iterator["RequestOutput"]:
        """Submit native requests in order using the loaded engine and adapter.

        Args:
            prompts: Text for engine tokenisation, or explicit prompt token IDs.
            sampling_params: Parameters for each native request.
            use_progress: Whether to show inference progress.
            batch_size: Optional request cap. Chunked requests must return one
                response per prompt within each chunk.

        Yields:
            Raw vLLM responses in request order.

        Raises:
            ValueError: If a chunk returns a different number of responses.
        """
        batches = (
            (
                prompts[start : start + batch_size]
                for start in range(0, len(prompts), batch_size)
            )
            if batch_size is not None
            else (prompts,)
        )
        llm = t.cast("LLM", self._model)
        for batch in batches:
            outputs = llm.generate(
                prompts=[
                    prompt
                    if isinstance(prompt, str)
                    else TokensPrompt(prompt_token_ids=list(prompt))
                    for prompt in batch
                ],
                sampling_params=sampling_params,
                use_tqdm=get_pbar if use_progress else False,
                lora_request=self.buffer.get("lora_request"),
            )
            if batch_size is not None and len(outputs) != len(batch):
                raise ValueError(
                    "vLLM returned an unexpected number of prompt responses"
                )
            yield from outputs

    def generate(self, inputs: dict) -> "GenerativeModelOutput":
        """Generate outputs from the model.

        Args:
            inputs:
                A batch of inputs to pass through the model.

        Returns:
            The generated model outputs.
        """
        # Compute max_tokens based on model type
        max_tokens: int = (
            REASONING_MAX_TOKENS
            if self.generative_type == GenerativeType.REASONING
            else self.dataset_config.max_generated_tokens
        )
        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            prompt_logprobs=None,
            logprobs=None,  # Set in _run_vllm_core from first_label_token_mapping
            temperature=GENERATION_KWARGS["temperature"],
            top_p=GENERATION_KWARGS["top_p"],
            top_k=int(GENERATION_KWARGS["top_k"]),
            repetition_penalty=GENERATION_KWARGS["repetition_penalty"],
            stop=[],  # Set in _run_vllm_core
            structured_outputs=None,  # Set in _run_vllm_core
        )
        completions, raw_outputs = self._run_vllm_core(inputs, "text", sampling_params)

        # Extract logprobs scores if available
        if self.buffer["first_label_token_mapping"] and sampling_params.logprobs:
            scores: c.Sequence[c.Sequence[c.Sequence[tuple[str, float]]]] = [
                [
                    [
                        (obj.decoded_token or "", obj.logprob)
                        for obj in token_logprobs_dict.values()
                    ]
                    for token_logprobs_dict in raw_output.outputs[0].logprobs or list()
                ]
                for raw_output in raw_outputs
            ]
            if isinstance(self.buffer["first_label_token_mapping"], dict):
                trimmed_scores = []
                for completion, sample_scores, raw_output in zip(
                    completions, scores, raw_outputs
                ):
                    output = raw_output.outputs[0]
                    selected_tokens = [
                        token_scores[token_id].decoded_token
                        if token_scores and token_id in token_scores
                        else None
                        for token_id, token_scores in zip(
                            output.token_ids, output.logprobs or list()
                        )
                    ]
                    emitted_tokens = [
                        token for token in selected_tokens if isinstance(token, str)
                    ]
                    generated_tokens = (
                        emitted_tokens
                        if len(emitted_tokens) == len(sample_scores)
                        else None
                    )
                    value = extract_classification_label(completion)
                    value_start = (
                        find_label_logprob_start(
                            logprobs_list=sample_scores,
                            value=value,
                            generated_tokens=generated_tokens,
                        )
                        if value is not None
                        else None
                    )
                    trimmed_scores.append(
                        sample_scores[value_start:]
                        if value_start is not None
                        else sample_scores
                    )
                scores = trimmed_scores
            return GenerativeModelOutput(sequences=completions, scores=scores)
        return GenerativeModelOutput(sequences=completions)

    def _run_vllm_core(
        self, inputs: dict, prompt_key: str, sampling_params: "SamplingParams"
    ) -> tuple[list[str], list]:
        """Run vLLM generation with given parameters.

        Shared implementation used by both generate() and score().

        Args:
            inputs:
                A batch of inputs to pass through the model.
            prompt_key:
                Key to extract prompts from inputs ("text" or "bpc_prompt").
            sampling_params:
                Sampling parameters for vLLM generation.

        Returns:
            Tuple of (completions, raw_outputs).

        Raises:
            InvalidBenchmark:
                If generation fails or prompts are too long.
        """
        # Set up label token mapping first (required for most tasks)
        self.buffer["first_label_token_mapping"] = get_first_label_token_mapping(
            dataset_config=self.dataset_config,
            model_config=self.model_config,
            tokeniser=self._tokeniser,
            generative_type=self.generative_type,
            log_metadata=self.log_metadata,
        )
        if (
            not self.buffer["first_label_token_mapping"]
            and self.dataset_config.task.requires_logprobs
        ):
            raise InvalidBenchmark(
                "The dataset requires logprobs, but we encountered an error when "
                "trying to get the first token of each label in the dataset. You can "
                "try running this benchmark with the --verbose flag or setting "
                "FULL_LOG=1 to see what the error was. Skipping this evaluation."
            )

        # Set up structured outputs
        structured_outputs = self._setup_structured_outputs(inputs)

        # Set up generation kwargs and sampling params
        generation_kwargs = self._setup_generation_kwargs()
        stop_tokens = self._setup_stop_tokens()
        sampling_params.stop = [t for t in stop_tokens if t]
        sampling_params.structured_outputs = structured_outputs
        sampling_params.temperature = generation_kwargs["temperature"]
        sampling_params.top_p = generation_kwargs["top_p"]
        sampling_params.top_k = int(generation_kwargs["top_k"])
        sampling_params.repetition_penalty = generation_kwargs["repetition_penalty"]

        # Set up logprobs if needed
        if sampling_params.prompt_logprobs is None:
            sampling_params.logprobs = (
                MAX_VLLM_LOGPROBS if self.buffer["first_label_token_mapping"] else None
            )

        # Compute token budget and prepare prompts
        max_context_length = min(self._tokeniser.model_max_length, MAX_CONTEXT_LENGTH)
        max_tokens_per_prompt = self._apply_token_budget(
            sampling_params, max_context_length
        )
        prompts = self._prepare_prompts(
            inputs, prompt_key, max_tokens_per_prompt, sampling_params
        )

        # Generate and parse outputs
        return self._generate_with_retries(prompts, sampling_params, max_context_length)

    def _apply_token_budget(
        self, sampling_params: "SamplingParams", max_context_length: int
    ) -> int:
        """Apply token budget and return max tokens per prompt.

        Args:
            sampling_params:
                The sampling parameters.
            max_context_length:
                The maximum context length.

        Returns:
            The maximum number of tokens per prompt.
        """
        if sampling_params.prompt_logprobs is not None:
            return max_context_length - sampling_params.max_tokens
        generation_budget, max_tokens_per_prompt = compute_token_budget(
            model_max_length=self._tokeniser.model_max_length,
            max_generated_tokens=self.dataset_config.max_generated_tokens,
        )
        if generation_budget < self.dataset_config.max_generated_tokens:
            log_once(
                f"The model {self.model_config.model_id!r} has a context length of "
                f"{max_context_length:,} tokens, which is too small to fit both "
                "the prompt and the dataset's full generation budget of "
                f"{self.dataset_config.max_generated_tokens:,} tokens. Reserving "
                f"{generation_budget:,} tokens for generation when budgeting "
                "prompt lengths instead.",
                level=logging.WARNING,
            )
            if self.generative_type != GenerativeType.REASONING:
                sampling_params.max_tokens = generation_budget
        return max_tokens_per_prompt

    def _generate_with_retries(
        self,
        prompts: list[str],
        sampling_params: "SamplingParams",
        max_context_length: int,
    ) -> tuple[list[str], list]:
        """Generate sequences with retry logic.

        Args:
            prompts:
                The list of prompts to generate from.
            sampling_params:
                The sampling parameters.
            max_context_length:
                The maximum context length.

        Returns:
            A tuple of (completions, raw_outputs).

        Raises:
            InvalidBenchmark:
                If generation fails after retries or outputs are invalid.
        """
        input_is_test = len(prompts) == 1 and len(set(prompts[0])) == 1
        num_attempts = 3
        truncation_attempts = 1
        oom_messages = [
            "out of memory",
            "outofmemory",
            "insufficient memory",
            "command buffer execution failed",
        ]

        def check_oom(error: Exception) -> None:
            """Raise a clear model error when generation failed from OOM.

            Args:
                error:
                    The exception raised by the vLLM generation attempt.

            Raises:
                InvalidModel:
                    If the exception indicates insufficient device memory.
            """
            if any(m in str(error).lower() for m in oom_messages):
                raise InvalidModel(
                    "vLLM ran out of device memory during generation. On "
                    "shared-memory devices (e.g. Apple Metal) the default GPU memory "
                    "utilization is often too high, since the reserved KV cache "
                    "leaves no room for the per-step allocations. Re-run with a lower "
                    "value, e.g. `--gpu-memory-utilization 0.3` (or lower). "
                    f"Underlying error: {str(error)}"
                ) from error

        for _ in range(num_attempts):
            try:
                bos = str(self._tokeniser.bos_token or "x")
                prompts = [p if p.strip() else bos for p in prompts]
                raw_outputs = list(
                    self._request_outputs(
                        prompts=prompts,
                        sampling_params=sampling_params,
                        use_progress=not input_is_test,
                    )
                )
                break
            except TypeError as e:
                log(
                    f"Encountered error during vLLM generation: {str(e)}. Retrying...",
                    level=logging.DEBUG,
                )
                sleep(1)
            except (ValueError, RuntimeError) as e:
                check_oom(e)
                trunc_msgs = [
                    r"prompt \(length [0-9]+\) is longer than the maximum model length",
                    "Sampled token IDs exceed the max model length",
                ]
                if any(
                    re.search(pat, str(e), flags=re.IGNORECASE) for pat in trunc_msgs
                ):
                    log(
                        "Prompts are too long, so truncating them and trying again...",
                        level=logging.WARNING,
                    )
                    log(f"The error message was: {str(e)}", level=logging.DEBUG)
                    extra = 50 * truncation_attempts
                    truncation_attempts += 1
                    tok = self._tokeniser(
                        text=prompts,
                        truncation=True,
                        max_length=max(
                            max_context_length - sampling_params.max_tokens - extra, 0
                        ),
                    )
                    prompts = _safe_batch_decode(
                        self._tokeniser, tok.input_ids, skip_special_tokens=True
                    )
                else:
                    raise InvalidBenchmark(
                        f"An error occurred during vLLM generation: {str(e)}"
                    ) from e
            except Exception as e:
                check_oom(e)
                if type(e).__name__ == "EngineDeadError" or "RPC call" in str(e):
                    raise InvalidBenchmark(
                        "The vLLM engine died during generation, likely due to a "
                        "worker RPC timeout. Consider raising "
                        "`VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS` or reducing the "
                        f"batch size. Underlying error: {str(e)}"
                    ) from e
                raise
        else:
            raise InvalidBenchmark(
                f"Could not generate sequences after {num_attempts} attempts."
            )
        return self._filter_and_parse_outputs(
            prompts=prompts, raw_outputs=raw_outputs, sampling_params=sampling_params
        )

    def _filter_and_parse_outputs(
        self, prompts: list[str], raw_outputs: list, sampling_params: "SamplingParams"
    ) -> tuple[list[str], list]:
        """Filter extra outputs and parse completions.

        Args:
            prompts:
                The list of prompts.
            raw_outputs:
                The raw model outputs.
            sampling_params:
                The sampling parameters.

        Returns:
            A tuple of (completions, raw_outputs).

        Raises:
            InvalidBenchmark:
                If the prompts and outputs do not match.
        """
        extra = len(raw_outputs) - len(prompts)
        if extra > 0:
            raw_outputs = raw_outputs[extra:]
            if not all(out.prompt == p for out, p in zip(raw_outputs, prompts)):
                raise InvalidBenchmark(
                    "The prompts and the model outputs do not match. "
                    f"There were {extra!r} extra outputs."
                )
            log(
                f"Filtered out {extra:,} extra outputs from the model, "
                "which occured as we interupted the generation when we truncated "
                "the prompts.",
                level=logging.DEBUG,
            )
        return self._parse_completions(raw_outputs, sampling_params)

    def _parse_completions(
        self, raw_outputs: list, sampling_params: "SamplingParams"
    ) -> tuple[list[str], list]:
        """Parse raw outputs into completions.

        Args:
            raw_outputs:
                The raw model outputs.
            sampling_params:
                The sampling parameters.

        Returns:
            A tuple of (completions, raw_outputs).

        Raises:
            InvalidBenchmark:
                If the number of completions doesn't match the outputs.
        """
        if sampling_params.prompt_logprobs is not None:
            return [""] * len(raw_outputs), raw_outputs
        completion_ids = [list(out.outputs[0].token_ids) for out in raw_outputs]
        completions = _safe_batch_decode(
            self._tokeniser, completion_ids, skip_special_tokens=False
        )
        completions = self._remove_reasoning_content(completions)
        completions = self._remove_stop_tokens(completions)
        comp_ids = self._tokeniser(text=completions).input_ids
        completions = _safe_batch_decode(
            self._tokeniser, comp_ids, skip_special_tokens=True
        )
        if len(completions) != len(raw_outputs):
            raise InvalidBenchmark(
                f"Expected {len(raw_outputs):,} completions, "
                f"but got {len(completions):,}."
            )
        return completions, raw_outputs

    def _remove_reasoning_content(self, completions: list[str]) -> list[str]:
        """Remove reasoning content from completions for reasoning models.

        Args:
            completions:
                The list of completion strings.

        Returns:
            The completions with reasoning content removed.
        """
        if (
            self.end_of_reasoning_token is None
            or self.generative_type != GenerativeType.REASONING
        ):
            return completions
        count = 0
        for idx, comp in enumerate(completions):
            if (
                isinstance(self.end_of_reasoning_token, str)
                and self.end_of_reasoning_token in comp
            ):
                completions[idx] = comp.split(self.end_of_reasoning_token)[-1]
            elif isinstance(
                self.end_of_reasoning_token, re.Pattern
            ) and self.end_of_reasoning_token.search(comp):
                completions[idx] = self.end_of_reasoning_token.split(comp)[-1]
            else:
                count += 1
                completions[idx] = ""
        if count > 0:
            log_once(
                f"The model {self.model_config.model_id!r} is a reasoning model, "
                f"but the generated output did not contain the end of reasoning token "
                f"({self.end_of_reasoning_token!r}) in {count:,}/{len(completions):,} "
                "of the samples. Using an empty string for all these samples instead.",
                level=logging.WARNING
                if count / len(completions) > 0.5
                else logging.DEBUG,
            )
        return completions

    def _remove_stop_tokens(self, completions: list[str]) -> list[str]:
        """Remove stop tokens from completions.

        Args:
            completions:
                The list of completion strings.

        Returns:
            The completions with stop tokens removed.
        """
        stop_tokens = self._setup_stop_tokens()
        pattern = re.compile("|".join(re.escape(t) for t in stop_tokens))
        return [re.split(pattern=pattern, string=c)[0].strip() for c in completions]

    def _setup_stop_tokens(self) -> list[str]:
        """Set up stopping tokens for generation.

        Returns:
            A list of stop tokens for generation.
        """
        stop_tokens: list[str] = self.custom_stop_tokens.copy()
        if self.generative_type == GenerativeType.BASE:
            stop_tokens.append("\n\n")
        if self._tokeniser.pad_token_id is not None:
            assert isinstance(self._tokeniser.pad_token, str), (
                f"The pad token for the model {self.model_config.model_id!r} "
                f"is not a string, which is unexpected: {self._tokeniser.pad_token!r}."
            )
            stop_tokens.append(self._tokeniser.pad_token)
        if self._tokeniser.eos_token_id is not None:
            assert isinstance(self._tokeniser.eos_token, str), (
                f"The EOS token for the model {self.model_config.model_id!r} "
                f"is not a string, which is unexpected: {self._tokeniser.eos_token!r}."
            )
            stop_tokens.append(self._tokeniser.eos_token)
            if self._tokeniser.pad_token_id is None:
                self._tokeniser.pad_token_id = self._tokeniser.eos_token_id
                self._tokeniser.pad_token = self._tokeniser.eos_token
        if self.end_of_chat_token_ids is not None:
            end_of_chat_token = self._tokeniser.decode(
                list(self.end_of_chat_token_ids)
            ).strip()
            if end_of_chat_token:
                stop_tokens.append(end_of_chat_token)
        return stop_tokens

    def _prepare_prompts(
        self,
        inputs: dict,
        prompt_key: str,
        max_tokens_per_prompt: int,
        sampling_params: "SamplingParams",
    ) -> list[str]:
        """Prepare and truncate prompts.

        Args:
            inputs:
                The input dictionary.
            prompt_key:
                The key for prompts in the inputs.
            max_tokens_per_prompt:
                Maximum tokens per prompt.
            sampling_params:
                The sampling parameters.

        Returns:
            A list of prepared and truncated prompts.
        """
        prompts: c.Sequence[str] = list(inputs[prompt_key])
        prompts = self._clean_empty_prompts(prompts)
        prompts = self._strip_prompts_if_needed(prompts)
        prompts = self._truncate_prompts_if_needed(
            prompts, max_tokens_per_prompt, sampling_params
        )
        return list(prompts)

    def _clean_empty_prompts(self, prompts: c.Sequence[str]) -> list[str]:
        """Replace empty prompts with BOS token.

        Args:
            prompts:
                The sequence of prompts.

        Returns:
            A list of prompts with empty prompts replaced by BOS token.
        """
        if any(len(prompt.strip()) == 0 for prompt in prompts):
            log("Found empty prompts, replacing with BOS token.", level=logging.DEBUG)
            return [
                prompt
                if len(prompt.strip()) > 0
                else str(self._tokeniser.bos_token or "x")
                for prompt in prompts
            ]
        return list(prompts)

    def _strip_prompts_if_needed(self, prompts: c.Sequence[str]) -> list[str]:
        """Strip prompts if the model's tokeniser requires it.

        Args:
            prompts:
                The sequence of prompts.

        Returns:
            A list of stripped prompts.
        """
        labels = list(self.dataset_config.prompt_label_mapping.values()) or [
            "negative",
            "positive",
        ]
        if self.generative_type == GenerativeType.BASE and should_prompts_be_stripped(
            labels_to_be_generated=labels, tokeniser=self._tokeniser
        ):
            log_once(
                f"Stripping prompts for model {self.model_config.model_id!r}.",
                level=logging.DEBUG,
            )
            return [p.strip() for p in prompts]
        return list(prompts)

    def _truncate_prompts_if_needed(
        self,
        prompts: c.Sequence[str],
        max_tokens_per_prompt: int,
        sampling_params: "SamplingParams",
    ) -> c.Sequence[str]:
        """Truncate prompts if they exceed the token budget.

        Args:
            prompts:
                The sequence of prompts.
            max_tokens_per_prompt:
                Maximum tokens per prompt.
            sampling_params:
                The sampling parameters.

        Returns:
            The truncated prompts.

        Raises:
            InvalidBenchmark:
                If the model type is not set.
        """
        tokenized = self._tokeniser(text=prompts, max_length=max_tokens_per_prompt)
        if all(len(ids) < max_tokens_per_prompt for ids in tokenized.input_ids):
            log_once(
                f"Truncation of prompts for model {self.model_config.model_id!r} is "
                "not needed, so skipping truncation.",
                level=logging.DEBUG,
            )
            return prompts
        log(
            f"Truncating prompts for the model {self.model_config.model_id!r} "
            f"to a maximum of {max_tokens_per_prompt:,} tokens.",
            level=logging.DEBUG,
        )
        if self.generative_type == GenerativeType.BASE:
            return self._truncate_base_prompts(
                prompts, max_tokens_per_prompt, sampling_params
            )
        if self.generative_type in (
            GenerativeType.INSTRUCTION_TUNED,
            GenerativeType.REASONING,
        ):
            return self._truncate_instruction_prompts(prompts, max_tokens_per_prompt)
        raise InvalidBenchmark("The model type is not set!")

    def _truncate_base_prompts(
        self,
        prompts: c.Sequence[str],
        max_tokens_per_prompt: int,
        sampling_params: "SamplingParams",
    ) -> c.Sequence[str]:
        """Truncate base model prompts from the left.

        Args:
            prompts:
                The sequence of prompts.
            max_tokens_per_prompt:
                Maximum tokens per prompt.
            sampling_params:
                The sampling parameters.

        Returns:
            The truncated prompts.
        """
        original_side = self._tokeniser.truncation_side
        if sampling_params.prompt_logprobs is not None:
            self._tokeniser.truncation_side = "left"
        try:
            truncated = self._tokeniser(
                text=prompts, max_length=max_tokens_per_prompt, truncation=True
            )
        finally:
            self._tokeniser.truncation_side = original_side
        return _safe_batch_decode(
            self._tokeniser, truncated.input_ids, skip_special_tokens=True
        )

    def _truncate_instruction_prompts(
        self, prompts: c.Sequence[str], max_tokens_per_prompt: int
    ) -> c.Sequence[str]:
        """Truncate instruction-tuned prompts by removing few-shot examples.

        Args:
            prompts:
                The sequence of prompts.
            max_tokens_per_prompt:
                Maximum tokens per prompt.

        Returns:
            The truncated prompts.
        """
        assert self.end_of_chat_token_ids is not None
        eoc_token = self._tokeniser.decode(list(self.end_of_chat_token_ids))
        segments = [
            (
                p.replace(self._tokeniser.bos_token, "")
                if self._tokeniser.bos_token
                else p
            ).split(eoc_token)
            for p in prompts
        ]
        for remove_count in range(1, self.dataset_config.num_few_shot_examples + 1):
            new_prompts = [eoc_token.join(seg[2 * remove_count :]) for seg in segments]
            tok = self._tokeniser(text=new_prompts, max_length=max_tokens_per_prompt)
            if all(len(ids) < max_tokens_per_prompt for ids in tok.input_ids):
                return new_prompts
        no_few_shot = [
            eoc_token.join(seg[2 * self.dataset_config.num_few_shot_examples :])
            for seg in segments
        ]
        log_once(
            f"Could not fit the prompts for the model {self.model_config.model_id!r} "
            f"within {max_tokens_per_prompt:,} tokens by removing few-shot examples, "
            "so hard-truncating them instead.",
            level=logging.WARNING,
        )
        truncated = self._tokeniser(
            text=no_few_shot, max_length=max_tokens_per_prompt, truncation=True
        )
        return _safe_batch_decode(
            self._tokeniser, truncated.input_ids, skip_special_tokens=True
        )

    def _setup_generation_kwargs(self) -> dict[str, t.Any]:
        """Set up generation kwargs from model config.

        Returns:
            A dictionary of generation kwargs configured from the model.
        """
        generation_kwargs = GENERATION_KWARGS.copy()
        if (generation_config := self.model_config.generation_config) is not None:
            changed_params = generation_config.to_diff_dict()
            for param_name in ["temperature", "top_p", "top_k", "repetition_penalty"]:
                if param_name in changed_params:
                    generation_kwargs[param_name] = changed_params[param_name]
                    log_once(
                        f"Using {param_name}={changed_params[param_name]} with the "
                        f"model {self.model_config.model_id!r} as specified in its "
                        "generation configuration.",
                        level=logging.DEBUG,
                    )
        return generation_kwargs

    def _setup_structured_outputs(
        self, inputs: dict[str, t.Any]
    ) -> "StructuredOutputsParams | None":
        """Set up structured outputs parameters.

        Args:
            inputs:
                The input dictionary for generation.

        Returns:
            StructuredOutputsParams if structured output is enabled, or None otherwise.
        """
        is_label_classification = self.dataset_config.task.task_group in {
            TaskGroup.SEQUENCE_CLASSIFICATION,
            TaskGroup.MULTIPLE_CHOICE_CLASSIFICATION,
        } and (
            bool(self.dataset_config.labels)
            or self.dataset_config.task.task_group
            == TaskGroup.MULTIPLE_CHOICE_CLASSIFICATION
        )
        if "bpc_prompt" in inputs:
            return None
        if (
            self.dataset_config.task.uses_structured_output or is_label_classification
        ) and self.generative_type == GenerativeType.REASONING:
            log_once(
                "The dataset uses structured output, but we are not using it as the "
                f"model {self.model_config.model_id!r} is a reasoning model.",
                level=logging.DEBUG,
            )
            return None
        if self.dataset_config.task.uses_structured_output:
            return self._structured_output_for_task(inputs)
        if is_label_classification:
            if self.dataset_config.labels:
                return self._structured_output_for_logprobs()
            return StructuredOutputsParams(
                json={
                    "type": "object",
                    "properties": {CLASSIFICATION_OUTPUT_KEY: {"type": "string"}},
                    "required": [CLASSIFICATION_OUTPUT_KEY],
                    "additionalProperties": False,
                }
            )
        log_once(
            "Not using structured generation as the dataset does not require it.",
            level=logging.DEBUG,
        )
        return None

    def _structured_output_for_logprobs(self) -> "StructuredOutputsParams":
        """Handle structured output for logprobs-based tasks.

        Returns:
            StructuredOutputsParams for logprobs-based tasks.
        """
        mapped_labels = [
            self.dataset_config.prompt_label_mapping[label]
            for label in self.dataset_config.labels
        ]
        schema = {
            "type": "object",
            "properties": {
                CLASSIFICATION_OUTPUT_KEY: {"type": "string", "enum": mapped_labels}
            },
            "required": [CLASSIFICATION_OUTPUT_KEY],
            "additionalProperties": False,
        }
        struct_output = StructuredOutputsParams(json=schema)
        log_once(
            f"Using structured generation with the JSON labels: {mapped_labels!r}.",
            level=logging.DEBUG,
        )
        return struct_output

    def _structured_output_for_task(
        self, inputs: dict[str, t.Any]
    ) -> "StructuredOutputsParams":
        """Handle structured output for task-based generation.

        Args:
            inputs:
                The input dictionary for generation.

        Returns:
            StructuredOutputsParams for the task.

        Raises:
            InvalidTask:
                If the task requires structured output but doesn't define it.
        """
        if self.dataset_config.task.structured_output_format is not None:
            return StructuredOutputsParams(
                json=self.dataset_config.task.structured_output_format.model_json_schema()
            )
        if self.dataset_config.task.task_group == TaskGroup.TOKEN_CLASSIFICATION:
            return self._so_token_classification()
        if self.dataset_config.task == LOGIC:
            return self._so_logic(inputs)
        raise InvalidTask(
            message=(
                "Task set to use structured output, but it neither defines "
                "an output structure nor is a token classification task "
                "- at least one of these must be true."
            )
        )

    def _so_logic(self, inputs: dict[str, t.Any]) -> "StructuredOutputsParams":
        """Handle structured output for LOGIC tasks.

        Args:
            inputs:
                The input dictionary for generation.

        Returns:
            StructuredOutputsParams for LOGIC tasks.
        """
        first_sample_raw = inputs["target_text"][0]
        first_sample = (
            json.loads(first_sample_raw)
            if isinstance(first_sample_raw, str)
            else first_sample_raw
        )
        object_keys = [k for k in first_sample.keys() if k.startswith("object_")]
        n = len(object_keys)
        k = len(first_sample[object_keys[0]]) if object_keys else 0
        keys_and_their_types: dict[str, t.Any] = {
            f"object_{i}": (list[str], ...) for i in range(1, n + 1)
        }
        answer_format_class = create_model("AnswerFormat", **keys_and_their_types)
        schema = answer_format_class.model_json_schema()
        log_once(
            f"LOGIC task with {n} objects and {k} attributes per object. "
            f"Using structured generation with the JSON schema: "
            f"{json.dumps(schema, ensure_ascii=False)}",
            level=logging.DEBUG,
        )
        return StructuredOutputsParams(json=schema)

    def _so_token_classification(self) -> "StructuredOutputsParams":
        """Handle structured output for token classification.

        Returns:
            StructuredOutputsParams for token classification.
        """
        tag_names = list(self.dataset_config.prompt_label_mapping.values())
        keys_and_their_types: dict[str, t.Any] = {
            tag_name: (conlist(str, max_length=5), ...) for tag_name in tag_names
        }
        answer_format_class = create_model("AnswerFormat", **keys_and_their_types)
        schema = answer_format_class.model_json_schema()
        log_once(
            "Using structured generation with the JSON schema: "
            f"{json.dumps(schema, ensure_ascii=False)}",
            level=logging.DEBUG,
        )
        return StructuredOutputsParams(json=schema)

    def collect_canary_completions(self, prompts: c.Sequence[str]) -> list[str]:
        """Generate deterministic raw continuations using the loaded vLLM engine.

        Args:
            prompts:
                Frozen canary prompts in corpus order.

        Returns:
            One raw continuation per prompt.
        """
        sampling_params = SamplingParams(
            max_tokens=6,
            prompt_logprobs=None,
            logprobs=None,
            temperature=0.0,
            top_p=1.0,
            top_k=-1,
            repetition_penalty=1.0,
            stop=[],
            structured_outputs=None,
        )
        max_context_length = min(self._tokeniser.model_max_length, MAX_CONTEXT_LENGTH)
        completions, _ = self._generate_with_retries(
            prompts=list(prompts),
            sampling_params=sampling_params,
            max_context_length=max_context_length,
        )
        return completions

    @property
    def data_collator(self) -> c.Callable[[list[dict[str, t.Any]]], dict[str, t.Any]]:
        """The data collator used to prepare samples during finetuning.

        Returns:
            The data collator.

        Raises:
            NotImplementedError:
                vLLM models do not provide a finetuning data collator.
        """
        raise NotImplementedError(
            "The `data_collator` property has not been implemented for vLLM models."
        )

    @property
    def extract_labels_from_generation(self) -> ExtractLabelsFunction:
        """The function used to extract the labels from the generated output.

        Returns:
            The function used to extract the labels from the generated output.
        """
        return _extract_labels_from_generation_helper(
            dataset_config=self.dataset_config,
            model_config=self.model_config,
            first_label_token_mapping=self.buffer["first_label_token_mapping"],
        )

    @property
    def generative_type(self) -> GenerativeType | None:
        """The generative type of the model.

        Returns:
            The generative type of the model, or None if it has not been set yet.
        """
        if self.benchmark_config.generative_type is not None:
            type_ = self.benchmark_config.generative_type
        elif self.model_config.param in {"thinking"}:
            type_ = GenerativeType.REASONING
        elif self.model_config.param in {"no-thinking"}:
            type_ = GenerativeType.INSTRUCTION_TUNED
        elif (
            hasattr(self, "end_of_reasoning_token")
            and self.end_of_reasoning_token is not None
        ):
            type_ = GenerativeType.REASONING
        elif not hasattr(self, "_tokeniser"):
            log_once(
                "The generative type of the model has not been set yet as the "
                "tokeniser has not been loaded.",
                level=logging.DEBUG,
            )
            return None
        elif (
            has_chat_template(tokeniser=self._tokeniser)
            or "instruct" in self.model_config.model_id.lower()
        ):
            type_ = GenerativeType.INSTRUCTION_TUNED
        else:
            type_ = GenerativeType.BASE
        log_once(
            f"Detected generative type {type_.name!r} for model "
            f"{self.model_config.model_id!r}",
            level=logging.DEBUG,
        )
        return type_

    @classmethod
    def get_model_config(
        cls, model_id: str, benchmark_config: "BenchmarkConfig"
    ) -> "ModelConfig":
        """Fetch the model configuration.

        Args:
            model_id:
                The model ID.
            benchmark_config:
                The benchmark configuration.

        Returns:
            The model configuration.

        Raises:
            InvalidModel:
                If the model does not exist.
        """
        resolved_model_id, revision, model_info = _lookup_model_info(
            model_id=model_id, benchmark_config=benchmark_config
        )
        if model_info is None:
            raise InvalidModel(f"The model {model_id!r} could not be found.")

        try:
            generation_config = GenerationConfig.from_pretrained(
                pretrained_model_name=resolved_model_id,
                revision=revision,
                cache_dir=benchmark_config.cache_dir,
                token=benchmark_config.api_key,
            )
        except OSError:
            generation_config = None

        model_id_components = split_model_id(model_id=model_id)

        return _build_model_config_helper(
            model_id=resolved_model_id,
            revision=revision,
            param=model_id_components.param,
            task=model_info.pipeline_tag,
            model_info=model_info,
            benchmark_config=benchmark_config,
            inference_backend=InferenceBackend.VLLM,
            model_type=ModelType.GENERATIVE,
            adapter_base_model_id=model_info.adapter_base_model_id,
            generation_config=generation_config,
        )

    @classmethod
    def model_exists(
        cls, model_id: str, benchmark_config: "BenchmarkConfig"
    ) -> bool | NeedsExtraInstalled | NeedsEnvironmentVariable:
        """Check if a model exists.

        Args:
            model_id:
                The model ID.
            benchmark_config:
                The benchmark configuration.

        Returns:
            Whether the model exists, or an error describing why we cannot check
            whether the model exists.
        """
        using_api = (
            benchmark_config.api_base is not None
            or benchmark_config.api_version is not None
        )
        if using_api:
            return False

        _, _, model_info = _lookup_model_info(
            model_id=model_id, benchmark_config=benchmark_config
        )
        return (
            model_info is not None
            and model_info.pipeline_tag in GENERATIVE_PIPELINE_TAGS
        )

    def prepare_dataset(
        self, dataset: "DatasetDict", task: "Task", itr_idx: int
    ) -> "DatasetDict":
        """Prepare the dataset for the model.

        This includes things like tokenisation.

        Args:
            dataset:
                The dataset to prepare.
            task:
                The task to prepare the dataset for.
            itr_idx:
                The index of the dataset in the iterator.

        Returns:
            The prepared dataset.
        """
        return _prepare_dataset_helper(
            dataset=dataset,
            task=task,
            model_config=self.model_config,
            dataset_config=self.dataset_config,
            benchmark_config=self.benchmark_config,
            generative_type=self.generative_type,
            itr_idx=itr_idx,
            always_populate_text_field=True,
            tokeniser=self._tokeniser,
            classification_output_key=(
                CLASSIFICATION_OUTPUT_KEY
                if (
                    self.dataset_config.task.task_group
                    in {
                        TaskGroup.SEQUENCE_CLASSIFICATION,
                        TaskGroup.MULTIPLE_CHOICE_CLASSIFICATION,
                    }
                )
                else None
            ),
        )

    def score(self, inputs: dict) -> "GenerativeModelOutput":
        """Compute BPC scores from prompt_logprobs.

        Args:
            inputs:
                A batch of inputs with bpc_prompt column.

        Returns:
            Model output with BPC scores.
        """
        sampling_params = _prompt_logprob_params(detokenize=True)
        completions, raw_outputs = self._run_vllm_core(
            inputs, "bpc_prompt", sampling_params
        )

        # Compute BPC scores
        bpc_scores = compute_bpc_scores_for_vllm_outputs(
            raw_outputs=raw_outputs, inputs=inputs, tokeniser=self._tokeniser
        )
        output = GenerativeModelOutput(sequences=completions)
        if bpc_scores is not None:
            output.bpc_scores = bpc_scores
        return output

    def score_candidates(self, inputs: dict) -> GenerativeModelOutput:
        """Score explicit candidate token sequences with native prompt logprobs.

        Args:
            inputs: Batch with text, candidate labels, and candidate continuations.

        Returns:
            Raw scores keyed by canonical label, canonical winners, and their text.

        Raises:
            InvalidBenchmark: If any row cannot be scored exactly.
        """
        if (
            self.generative_type != GenerativeType.BASE
            or self.dataset_config.task.task_group not in CANDIDATE_TASK_GROUPS
        ):
            raise InvalidBenchmark(
                "Candidate scoring requires a base decoder and classification dataset"
            )
        try:
            continuation_scores = score_candidates(
                prompts=inputs["text"],
                candidates=inputs["candidate_continuations"],
                encode=self._tokeniser.encode,
                scorer=self._score_candidate_tokens,
                max_length=min(self._tokeniser.model_max_length, MAX_CONTEXT_LENGTH)
                - _PROMPT_LOGPROB_GENERATION_TOKENS,
            )
            scores = []
            winners = []
            sequences = []
            for labels, row_scores in zip(
                inputs["candidate_labels"], continuation_scores, strict=True
            ):
                label_scores = dict(zip(labels, row_scores.values(), strict=True))
                winner = select_candidate_label(labels=labels, scores=label_scores)
                scores.append(label_scores)
                winners.append(winner)
                sequences.append(list(row_scores)[labels.index(winner)])
        except (ValueError, RuntimeError, TypeError, AttributeError, KeyError) as error:
            raise InvalidBenchmark(
                f"Candidate log-likelihood scoring failed: {error}"
            ) from error
        return GenerativeModelOutput(
            sequences=sequences, predicted_labels=winners, candidate_scores=scores
        )

    @property
    def trainer_class(self) -> t.Type["Trainer"]:
        """The Trainer class to use for finetuning.

        Returns:
            The Trainer class.

        Raises:
            NotImplementedError:
                vLLM models do not provide a finetuning trainer.
        """
        raise NotImplementedError(
            "The `trainer_class` property has not been implemented for vLLM models."
        )

    def update_dataset_config(self, dataset_config: "DatasetConfig") -> t.Self:
        """Update the dataset config registered in the benchmark module.

        Args:
            dataset_config:
                The new dataset config.

        Returns:
            The benchmark module.

        Raises:
            InvalidBenchmark:
                If the dataset requires logprobs, but we weren't able to update the
                first label token mapping.
        """
        self.dataset_config = dataset_config
        if self.benchmark_config.use_candidate_loglikelihood:
            return self
        self.buffer["first_label_token_mapping"] = get_first_label_token_mapping(
            dataset_config=self.dataset_config,
            model_config=self.model_config,
            tokeniser=self._tokeniser,
            generative_type=self.generative_type,
            log_metadata=self.log_metadata,
        )
        if (
            not self.buffer["first_label_token_mapping"]
            and self.dataset_config.task.requires_logprobs
        ):
            raise InvalidBenchmark(
                "The dataset requires logprobs, but we encountered an error when "
                "trying to get the first token of each label in the dataset. You can "
                "try running this benchmark with the --verbose flag or setting "
                "FULL_LOG=1 to see what the error was. Skipping this evaluation."
            )
        return self


def _prompt_logprob_params(*, detokenize: bool) -> "SamplingParams":
    """Request native prompt probabilities with one throwaway token.

    Args:
        detokenize: Whether to enable vLLM's text stop handling for the token.

    Returns:
        Sampling parameters that request the actual token at each prompt position.
    """
    return SamplingParams(
        max_tokens=_PROMPT_LOGPROB_GENERATION_TOKENS,
        prompt_logprobs=BPC_LOGPROBS,
        temperature=0.0,
        detokenize=detokenize,
    )


def _safe_batch_decode(
    tokeniser: Tokeniser, sequences: list[list[int]], skip_special_tokens: bool
) -> list[str]:
    """Safely decode sequences of token IDs using batch_decode or individual decode.

    Attempts to use the tokeniser's batch_decode method first. If that fails
    with an AttributeError (e.g., for custom tokenisers that don't implement
    batch_decode), falls back to calling decode for each sequence individually.

    Args:
        tokeniser:
            The tokeniser to use for decoding.
        sequences:
            List of token ID sequences to decode.
        skip_special_tokens:
            Whether to skip special tokens during decoding.

    Returns:
        List of decoded strings.
    """
    try:
        return tokeniser.batch_decode(
            sequences, skip_special_tokens=skip_special_tokens
        )
    except AttributeError:
        log_once(
            "Tokeniser does not support batch_decode, falling back to individual "
            "decode calls",
            level=logging.WARNING,
        )
        return [
            t.cast(str, tokeniser.decode(seq, skip_special_tokens=skip_special_tokens))
            for seq in sequences
        ]


def compute_token_budget(
    model_max_length: int, max_generated_tokens: int
) -> tuple[int, int]:
    """Compute the generation and per-prompt token budgets for a model.

    The generation budget cannot exceed the model's context length, and we
    additionally need to reserve room for the prompt. For models whose context is
    too small to fit both the prompt and the dataset's full generation budget, we
    shrink the generation budget (down to half the context) so that the prompt
    retains room, rather than truncating the prompt down to nothing.

    Args:
        model_max_length:
            The maximum context length of the model's tokeniser.
        max_generated_tokens:
            The dataset's configured number of tokens to generate.

    Returns:
        A pair ``(generation_budget, max_tokens_per_prompt)``, being the number of
        tokens reserved for generation and the resulting maximum number of tokens
        allowed in a prompt, respectively.

    Raises:
        InvalidBenchmark:
            If the model's context length is too small to fit any prompt alongside
            the generation budget.
    """
    max_context_length = min(model_max_length, MAX_CONTEXT_LENGTH)
    generation_budget = min(max_generated_tokens, max(max_context_length // 2, 1))
    max_tokens_per_prompt = max_context_length - generation_budget
    if max_tokens_per_prompt <= 0:
        raise InvalidBenchmark(
            f"The model's context length of {max_context_length:,} tokens is too "
            "small to fit any prompt alongside its generation budget, so it cannot "
            "be benchmarked on this dataset."
        )
    return generation_budget, max_tokens_per_prompt


def get_custom_stop_tokens(
    model: "LLM",
    tokeniser: Tokeniser,
    model_id: str,
    generative_type: GenerativeType | None,
) -> list[str]:
    """Get the stop tokens for a generative model.

    Args:
        model:
            The vLLM model.
        tokeniser:
            The tokeniser.
        model_id:
            The model ID.
        generative_type:
            The generative type of the model.

    Returns:
        A list of stop tokens.
    """
    candidate_stop_tokens = CUSTOM_STOP_TOKENS

    prompt = "Hello"
    if has_chat_template(tokeniser=tokeniser):
        templated_prompt = apply_chat_template(
            conversation=[dict(role="user", content=prompt)],
            tokeniser=tokeniser,
            tokenise=False,
            add_generation_prompt=True,
            enable_thinking=generative_type == GenerativeType.REASONING,
        )
        assert isinstance(templated_prompt, str)
        prompt = templated_prompt

    max_tokens = (
        REASONING_MAX_TOKENS if generative_type == GenerativeType.REASONING else 10
    )
    output = model.generate(
        prompts=[prompt],
        sampling_params=SamplingParams(max_tokens=max_tokens, temperature=0.0),
        use_tqdm=False,
    )[0]
    completion = tokeniser.decode(token_ids=list(output.outputs[0].token_ids))

    stop_tokens = [
        stop_token
        for stop_token in candidate_stop_tokens
        if stop_token in prompt or stop_token in completion
    ]
    if stop_tokens:
        log(
            f"Found the following custom stop tokens for model {model_id!r}: "
            f"{stop_tokens}.",
            level=logging.DEBUG,
        )
    else:
        log(f"Found no custom stop tokens for model {model_id!r}.", level=logging.DEBUG)

    return stop_tokens


def get_end_of_reasoning_token(
    model: "LLM", tokeniser: Tokeniser, model_config: "ModelConfig"
) -> str | re.Pattern | None:
    """Get the end-of-reasoning token for a generative model.

    Args:
        model:
            The vLLM model.
        tokeniser:
            The tokeniser.
        model_config:
            The model configuration.

    Returns:
        The end of reasoning token, or None if it could not be found.
    """
    model_id = model_config.model_id

    # Create a prompt to check if the model uses the reasoning tokens
    prompt = "What is your name?"
    if has_chat_template(tokeniser=tokeniser):
        extra_kwargs = dict()
        if model_config.param in {"thinking", "no-thinking"}:
            extra_kwargs["enable_thinking"] = model_config.param == "thinking"
        templated_prompt = apply_chat_template(
            conversation=[dict(role="user", content=prompt)],
            tokeniser=tokeniser,
            tokenise=False,
            add_generation_prompt=True,
            **extra_kwargs,
        )
        assert isinstance(templated_prompt, str)
        prompt = templated_prompt

    # Check that the beginning-of-reasoning token is actually used by the model
    output = model.generate(
        prompts=[prompt], sampling_params=SamplingParams(max_tokens=10), use_tqdm=False
    )[0]
    completion = tokeniser.decode(token_ids=list(output.outputs[0].token_ids))
    bor_reasoning_matches = [
        (bor_token, eor_token)
        for bor_token, eor_token in REASONING_TOKENS
        if (
            (
                isinstance(bor_token, str)
                and (bor_token in prompt or bor_token in completion)
            )
            or (
                isinstance(bor_token, re.Pattern)
                and (
                    bor_token.search(prompt) is not None
                    or bor_token.search(completion) is not None
                )
            )
        )
    ]
    if not bor_reasoning_matches:
        log_once(
            f"The model {model_id!r} did not generate any beginning-of-reasoning "
            "tokens in the prompt or the completion. Assuming the model is not a "
            "reasoning model.",
            level=logging.DEBUG,
        )
        return None

    # Check that the end-of-reasoning token is actually used by the model
    output = model.generate(
        prompts=[prompt],
        sampling_params=SamplingParams(max_tokens=REASONING_MAX_TOKENS),
        use_tqdm=False,
    )[0]
    completion = tokeniser.decode(token_ids=list(output.outputs[0].token_ids))
    eor_reasoning_matches = [
        (bor_token, eor_token)
        for bor_token, eor_token in bor_reasoning_matches
        if (
            (isinstance(eor_token, str) and eor_token in completion)
            or (
                isinstance(eor_token, re.Pattern)
                and eor_token.search(completion) is not None
            )
        )
    ]
    if not eor_reasoning_matches:
        log_once(
            f"The model {model_id!r} did not generate any end-of-reasoning "
            "tokens in the prompt or the completion, even though it generated "
            "the beginning-of-reasoning tokens "
            f"{[bor_token for bor_token, _ in bor_reasoning_matches]!r}. "
            "This is probably not correct, so please report this issue.",
            level=logging.WARNING,
        )
        return None

    if len(eor_reasoning_matches) > 1:
        log_once(
            f"Found multiple reasoning tokens {eor_reasoning_matches} for "
            f"model {model_id!r}. Using {eor_reasoning_matches[0]!r} as "
            "the reasoning token. If this is not the correct reasoning token, "
            "please report this issue.",
            level=logging.WARNING,
        )

    bor_token, eor_token = eor_reasoning_matches[0]

    bor_token_logging: str = (
        bor_token if isinstance(bor_token, str) else bor_token.pattern
    )
    eor_token_logging: str = (
        eor_token if isinstance(eor_token, str) else eor_token.pattern
    )
    log_once(
        f"Detected beginning-of-reasoning token {bor_token_logging!r} and "
        f"end-of-reasoning token {eor_token_logging!r} for model {model_id!r}.",
        level=logging.DEBUG,
    )

    return eor_token


def get_true_max_model_len(hf_model_config: "PretrainedConfig") -> int:
    """Get the true maximum context length of a model.

    Args:
        hf_model_config:
            The Hugging Face model configuration.

    Returns:
        The maximum context length.
    """
    potential_max_model_length_config_names = [
        "max_position_embeddings",
        "max_sequence_length",
        "model_max_length",
        "n_positions",
    ]
    true_max_model_len_candidates: list[int] = list()
    for config_name in potential_max_model_length_config_names:
        if hasattr(hf_model_config, config_name):
            model_len = getattr(hf_model_config, config_name)
            if model_len is not None:
                true_max_model_len_candidates.append(model_len)

    true_max_model_len = (
        min(true_max_model_len_candidates)
        if len(true_max_model_len_candidates) > 0
        else MAX_CONTEXT_LENGTH
    )
    return true_max_model_len


def load_model(
    model_config: "ModelConfig",
    benchmark_config: "BenchmarkConfig",
    attention_backend: str | None,
    generative_type: "GenerativeType",
    true_max_model_len: int,
    tokeniser: Tokeniser,
    hf_model_config: "PretrainedConfig",
) -> "LLM":
    """Load the model.

    Args:
        model_config:
            The model configuration.
        benchmark_config:
            The benchmark configuration.
        attention_backend:
            The attention backend to use, or None to use the vLLM default.
        generative_type:
            The generative type of the model.
        true_max_model_len:
            The maximum context length of the model.
        tokeniser:
            The tokeniser associated with the model.
        hf_model_config:
            The Hugging Face model configuration.

    Returns:
        The loaded model.
    """
    model_id = model_config.adapter_base_model_id or model_config.model_id
    revision = (
        model_config.revision if model_config.adapter_base_model_id is None else "main"
    )

    dtype, quantization = _determine_dtype(hf_model_config)

    download_dir = (
        str(Path(model_config.model_cache_dir) / "base_model")
        if model_config.adapter_base_model_id is not None
        else str(model_config.model_cache_dir)
    )

    os.environ.setdefault(
        "VLLM_CACHE_ROOT", str((Path(benchmark_config.cache_dir) / "vllm").resolve())
    )

    vllm_params = get_vllm_tokenisation_params(
        tokeniser=tokeniser, model_config=model_config
    )

    if hasattr(vllm.config, "attention") and attention_backend is not None:
        vllm_params["attention_config"] = AttentionConfig(backend=attention_backend)  # ty: ignore[invalid-argument-type]

    clear_vllm()

    hf_overrides = _prepare_hf_overrides(
        hf_model_config=hf_model_config, model_id=model_id
    )

    distributed_executor_backend, tensor_parallel_size, pipeline_parallel_size = (
        select_backend_and_parallelism(force_single_gpu=False)
    )

    model_location = (
        model_id
        if internet_connection_available() or Path(model_id).is_dir()
        else resolve_model_path(download_dir=download_dir)
    )

    max_model_len = min(
        true_max_model_len,
        MAX_CONTEXT_LENGTH + REASONING_MAX_TOKENS
        if generative_type == GenerativeType.REASONING
        else MAX_CONTEXT_LENGTH,
    )

    def _create_wrapped(force_single_gpu: bool = False) -> "LLM":
        """Create the model with the selected single- or multi-GPU settings.

        Args:
            force_single_gpu (optional):
                Whether to force single-GPU execution. Defaults to False.

        Returns:
            The loaded vLLM model.
        """
        return _create_llm_instance(
            model_location=model_location,
            download_dir=download_dir,
            benchmark_config=benchmark_config,
            max_model_len=max_model_len,
            revision=revision,
            quantization=quantization,
            dtype=dtype,
            hf_overrides=hf_overrides,
            vllm_params=vllm_params,
            model_config=model_config,
            hf_model_config=hf_model_config,
            force_single_gpu=force_single_gpu,
        )

    try:
        model = _create_wrapped(False)
    except (RuntimeError, ValueError, OSError) as e:
        model = _handle_model_load_error(
            error=e,
            model_id=model_id,
            benchmark_config=benchmark_config,
            create_llm_fn=_create_wrapped,
        )

    model.config = hf_model_config
    return model


def _create_llm_instance(
    model_location: str,
    download_dir: str,
    benchmark_config: "BenchmarkConfig",
    max_model_len: int,
    revision: str,
    quantization: str | None,
    dtype: str | torch.dtype,
    hf_overrides: dict[str, t.Any],
    vllm_params: dict[str, t.Any],
    model_config: "ModelConfig",
    hf_model_config: "PretrainedConfig",
    force_single_gpu: bool = False,
) -> "LLM":
    """Create a vLLM LLM instance.

    Args:
        model_location:
            Path or ID of the model.
        download_dir:
            Directory for downloading model weights.
        benchmark_config:
            Benchmark configuration.
        max_model_len:
            Maximum model length.
        revision:
            Model revision.
        quantization:
            Quantization method.
        dtype:
            Data type.
        hf_overrides:
            Hugging Face overrides.
        vllm_params:
            vLLM parameters.
        model_config:
            Model configuration.
        hf_model_config:
            The Hugging Face model configuration.
        force_single_gpu (optional):
            If True, forces tensor parallelism to 1. Defaults to False.

    Returns:
        The loaded vLLM LLM instance.
    """
    backend, tp_size, pp_size = select_backend_and_parallelism(
        force_single_gpu=force_single_gpu, hf_model_config=hf_model_config
    )

    llm_kwargs: dict[str, t.Any] = {
        "model": model_location,
        "tokenizer": model_location,
        "gpu_memory_utilization": benchmark_config.gpu_memory_utilization,
        "max_model_len": max_model_len,
        "max_num_batched_tokens": max_model_len,
        "download_dir": download_dir,
        "trust_remote_code": benchmark_config.trust_remote_code,
        "revision": revision,
        "seed": 4242,
        "distributed_executor_backend": backend,
        "tensor_parallel_size": tp_size,
        "pipeline_parallel_size": pp_size,
        "disable_custom_all_reduce": True,
        "quantization": quantization,
        "dtype": dtype,  # ty: ignore[invalid-argument-type]
        "enforce_eager": True,
        "enable_prefix_caching": False,
        "enable_flashinfer_autotune": False,
        "enable_lora": model_config.adapter_base_model_id is not None,
        "max_lora_rank": 256,
        "language_model_only": True,
        "chat_template": "{{ messages[0]['content'] }}",
        "limit_mm_per_prompt": {"image": 0, "video": 0, "audio": 0},
        "runner": "generate",
        **({"hf_overrides": hf_overrides} if hf_overrides else {}),
        **vllm_params,
    }
    return LLM(**llm_kwargs)


def select_backend_and_parallelism(
    force_single_gpu: bool = False, hf_model_config: "PretrainedConfig | None" = None
) -> tuple[str, int, int]:
    """Determine the distributed backend and parallelism for vLLM.

    Args:
        force_single_gpu (optional):
            If True, forces tensor parallelism to 1. Defaults to False.
        hf_model_config (optional):
            The Hugging Face model configuration, used to keep the tensor parallel
            size compatible with Mixture-of-Experts expert weight alignment. If None,
            no such adjustment is made. Defaults to None.

    Returns:
        Backend, tensor parallel size, and pipeline parallel size.
    """
    if not torch.cuda.is_available():
        # Non-CUDA backends (e.g. Apple Metal, CPU) only ever expose a single device
        # here, and their vLLM plugins don't support the multiprocessing executor —
        # the Metal plugin rejects the worker's "mps" device. Use the in-process
        # executor instead, which vLLM also selects by default for a single device.
        #
        # vLLM still initialises a gloo process group to talk to its engine-core
        # subprocess, rendezvousing on the host's primary IP. On macOS that address is
        # often unreachable from the host itself, so the rendezvous hangs indefinitely.
        # Pin it to loopback (without clobbering an explicit user setting).
        os.environ.setdefault("VLLM_HOST_IP", "127.0.0.1")
        return "uni", 1, 1

    # If forcing single GPU, skip multi-node setup entirely
    if force_single_gpu:
        return "mp", 1, 1

    if not ray.is_initialized():
        try:
            ray.init(address="auto", ignore_reinit_error=True)
        except Exception as e:
            if "could not find any running ray instance" not in str(e).lower():
                log_once(
                    f"Ray initialisation failed with a {type(e)} exception: {e}",
                    level=logging.DEBUG,
                )

    is_ray = ray.is_initialized()
    local_gpu_count = torch.cuda.device_count()

    if is_ray:
        resources = ray.cluster_resources()
        total_gpus = int(resources.get("GPU", 0))
    else:
        total_gpus = local_gpu_count

    using_multiple_nodes = total_gpus > local_gpu_count
    if is_ray and using_multiple_nodes:
        distributed_executor_backend = "ray"
        tensor_parallel_size = local_gpu_count if local_gpu_count > 0 else 1
        pipeline_parallel_size = max(1, total_gpus // tensor_parallel_size)
        log_once(
            f"Detected a multi-node setup with {pipeline_parallel_size:,} nodes, each "
            f"with {tensor_parallel_size:,} GPUs, so using `ray` as the "
            "distributed backend.",
            level=logging.DEBUG,
        )
    else:
        distributed_executor_backend = "mp"
        tensor_parallel_size = local_gpu_count if local_gpu_count > 0 else 1
        pipeline_parallel_size = 1
        log_once(
            f"Detected a single-node setup with {tensor_parallel_size:,} GPUs, "
            "so using the multiprocessing distributed backend.",
            level=logging.DEBUG,
        )

    tensor_parallel_size = _moe_aligned_tensor_parallel_size(
        tensor_parallel_size=tensor_parallel_size, hf_model_config=hf_model_config
    )

    return distributed_executor_backend, tensor_parallel_size, pipeline_parallel_size


def _moe_aligned_tensor_parallel_size(
    tensor_parallel_size: int, hf_model_config: "PretrainedConfig | None"
) -> int:
    """Reduce the tensor parallel size to keep MoE expert weights 128-aligned.

    Fused Mixture-of-Experts kernels (notably the FlashInfer TRTLLM MoE kernels used
    on Blackwell GPUs) require the per-GPU expert intermediate size to be a multiple
    of 128. vLLM shards ``moe_intermediate_size`` across the tensor parallel ranks, so
    a tensor parallel size that leaves a non-128-aligned shard crashes the worker
    during memory profiling with a "second dimension of weights must be a multiple of
    128" error. That error is only ever printed from the worker subprocess and never
    reaches the caller (the engine surfaces a generic "see root cause above" error), so
    it cannot be caught and retried reactively. Instead we pick, up front, the largest
    tensor parallel size not exceeding the requested one that keeps the shard
    128-aligned, falling back to 1.

    Args:
        tensor_parallel_size:
            The requested tensor parallel size.
        hf_model_config:
            The Hugging Face model configuration, or None if unavailable.

    Returns:
        A tensor parallel size that keeps the MoE expert intermediate size a multiple
        of 128 per GPU. Non-MoE models are returned unchanged.
    """
    if hf_model_config is None or tensor_parallel_size <= 1:
        return tensor_parallel_size

    moe_intermediate_size = getattr(hf_model_config, "moe_intermediate_size", None)
    if not isinstance(moe_intermediate_size, int) or moe_intermediate_size <= 0:
        return tensor_parallel_size

    aligned_size = tensor_parallel_size
    while aligned_size > 1 and moe_intermediate_size % (128 * aligned_size) != 0:
        aligned_size -= 1

    if aligned_size != tensor_parallel_size:
        log_once(
            f"Reducing the tensor parallel size from {tensor_parallel_size:,} to "
            f"{aligned_size:,}, since the Mixture-of-Experts expert intermediate size "
            f"({moe_intermediate_size:,}) would otherwise not be a multiple of 128 per "
            "GPU, which the fused MoE kernels require (notably on Blackwell GPUs).",
            level=logging.INFO,
        )

    return aligned_size


def _determine_dtype(
    hf_model_config: "PretrainedConfig",
) -> tuple[str | torch.dtype, str | None]:
    """Determine the dtype and quantization for loading.

    Args:
        hf_model_config:
            The Hugging Face model configuration.

    Returns:
        Tuple of (dtype, quantization).

    Raises:
        NeedsExtraInstalled:
            If quantized model requires missing packages.
    """
    dtype: str | torch.dtype = "auto"

    if hf_model_config.dtype == torch.float32:
        if torch.cuda.is_bf16_supported():
            log(
                "You are loading a model with dtype FP32, which we will convert to "
                "BF16 as FP32 is not supported by vLLM and BF16 is supported by your "
                "GPU.",
                level=logging.WARNING,
            )
            dtype = torch.bfloat16
        else:
            log(
                "You are loading a model with dtype FP32, which we will convert to "
                "FP16 as FP32 is not supported by vLLM and BF16 is not supported by "
                "your GPU.",
                level=logging.WARNING,
            )
            dtype = torch.float16

    if hf_model_config.dtype == torch.bfloat16:
        min_cuda_compute_capability = get_min_cuda_compute_capability()
        required_capability = VLLM_BF16_MIN_CUDA_COMPUTE_CAPABILITY

        if min_cuda_compute_capability is not None:
            if min_cuda_compute_capability < required_capability:
                log(
                    f"You are loading a model with dtype {hf_model_config.dtype}, "
                    "which vLLM only supports for CUDA devices with CUDA compute "
                    f"capability >={required_capability}. You are using one or more "
                    f"devices with compute capability {min_cuda_compute_capability}. "
                    "Setting dtype to float16 instead.",
                    level=logging.WARNING,
                )
                dtype = torch.float16

    quantization: str | None = None
    if hasattr(hf_model_config, "quantization_config"):
        quantization = hf_model_config.quantization_config.get("quant_method")

    if quantization == "gptq" and (
        importlib.util.find_spec("auto_gptq") is None
        or importlib.util.find_spec("optimum") is None
    ):
        raise NeedsExtraInstalled(extra="quantization")
    if quantization == "awq" and importlib.util.find_spec("awq") is None:
        raise NeedsExtraInstalled(extra="quantization")

    if quantization is not None:
        log(
            f"You are loading a quantized model with quantization {quantization}. "
            "Forcing the vLLM dtype to 'auto'",
            level=logging.WARNING,
        )
        dtype = "auto"

    return dtype, quantization


def _handle_model_load_error(
    error: Exception,
    model_id: str,
    benchmark_config: "BenchmarkConfig",
    create_llm_fn: c.Callable[[bool], "LLM"],
) -> "LLM":
    """Handle model loading errors with retries.

    Args:
        error:
            The exception raised during model loading.
        model_id:
            The model ID.
        benchmark_config:
            Benchmark configuration.
        create_llm_fn:
            Function to create LLM instance.

    Returns:
        Loaded LLM instance.

    Raises:
        InvalidModel:
            If model cannot be loaded.
    """
    error_str = str(error)

    has_missing_processor = (
        "Can't load image processor" in error_str
        and "preprocessor_config.json" in error_str
    )
    if has_missing_processor:
        log(
            f"Model {model_id!r} is missing an image processor config. Retrying "
            "without image processing since EuroEval only does text inference.",
            level=logging.DEBUG,
        )
        try:
            with _skip_image_processor_context():
                return create_llm_fn(False)
        except (RuntimeError, ValueError, OSError) as retry_e:
            raise InvalidModel(
                f"The model {model_id!r} could not be loaded. The error was "
                f"{retry_e!r}."
            ) from retry_e

    multimodal_patterns = [
        "multimodal budget",
        "MM input",
        "image input",
        "vision model",
    ]
    if any(pattern in error_str for pattern in multimodal_patterns):
        log(
            f"Model {model_id!r} triggered multimodal error during initialisation. "
            "Retrying with multimodal inputs disabled since EuroEval only does "
            "text inference.",
            level=logging.DEBUG,
        )
        try:
            with _skip_image_processor_context():
                return create_llm_fn(False)
        except (RuntimeError, ValueError, OSError) as retry_e:
            raise InvalidModel(
                f"The model {model_id!r} could not be loaded in text-only mode. "
                f"The error was {retry_e!r}."
            ) from retry_e

    if "attention heads" in error_str and "divisible by tensor parallel" in error_str:
        log(
            f"Model {model_id!r} failed with tensor parallel error. "
            "Retrying with single GPU.",
            level=logging.DEBUG,
        )
        try:
            return create_llm_fn(True)
        except (RuntimeError, ValueError, OSError) as retry_e:
            raise InvalidModel(
                f"The model {model_id!r} could not be loaded even with "
                f"single GPU. The error was {retry_e!r}."
            ) from retry_e

    if "awaiting a review from the repo authors" in str(error):
        raise InvalidModel(
            f"The model {model_id!r} is awaiting a review from the repository "
            "authors. Please try again later."
        ) from error

    if "trust_remote_code" in str(error):
        raise InvalidModel(
            f"Loading the model {model_id!r} needs to trust remote code. "
            "If you trust the suppliers of this model, then you can enable "
            "this by setting the `--trust-remote-code` flag."
        ) from error

    if "See stack trace for root cause." in str(
        error
    ) or "See root cause above." in str(error):
        msg = (
            f"The model {model_id!r} could not be loaded, but vLLM did not mention "
            f"exactly what happened. "
        )
        if benchmark_config.verbose:
            msg += (
                "Since you're running in verbose mode, you might see a descriptive "
                "error above already. Note however that if the error message urges "
                "you to use the attention backend 'FLEX_ATTENTION', please try "
                "setting it to 'TRITON_ATTN' instead using the "
                "`--attention-backend` CLI argument, as that often solves the "
                "issue, whereas 'FLEX_ATTENTION' usually doesn't. If you don't "
                "see any descriptive error above, then you can try "
            )
        else:
            msg += "Try "
        msg += (
            "re-running the benchmark with the environment variable `FULL_LOG` "
            "set to `1` to see the full stack trace. E.g., "
            f"`FULL_LOG=1 euroeval --model {model_id}`."
        )
        raise InvalidModel(msg) from error

    raise InvalidModel(
        f"The model {model_id!r} could not be loaded. The error was {error!r}."
    ) from error


@contextlib.contextmanager
def _skip_image_processor_context() -> c.Generator[None, None, None]:
    """Suppress missing image processor errors during model loading.

    Some models have multimodal architectures (e.g. Mistral3ForConditionalGeneration)
    but are released without the preprocessor_config.json that transformers needs to
    load the image processor. Since EuroEval only does text inference, we can safely
    return None for the image processor and let vLLM load the text backbone normally.

    This context manager also sets environment flags to instruct vLLM to skip
    multimodal initialisation.

    Yields:
        Control to the model-loading operation with multimodal initialisation skipped.
    """
    original_func = AutoImageProcessor.from_pretrained.__func__

    @classmethod  # type: ignore[misc]
    def patched(
        cls: type, pretrained_model_name_or_path: str, *args: object, **kwargs: object
    ) -> object:
        """Load an image processor, tolerating absent text-only processor files.

        Args:
            cls:
                The image processor class.
            pretrained_model_name_or_path:
                The model path or repository identifier.
            *args:
                Additional positional arguments for the original loader.
            **kwargs:
                Additional keyword arguments for the original loader.

        Returns:
            The loaded image processor, or None when its config is absent.

        Raises:
            OSError:
                If loading fails for a reason other than a missing image processor.
        """
        try:
            return original_func(cls, pretrained_model_name_or_path, *args, **kwargs)  # ty: ignore[invalid-argument-type]
        except OSError as e:
            if "Can't load image processor" in str(
                e
            ) and "preprocessor_config.json" in str(e):
                return None
            raise

    AutoImageProcessor.from_pretrained = patched  # ty: ignore[invalid-assignment]

    # Set environment flags to tell vLLM to skip multimodal initialisation
    original_mm_limit = os.environ.get("VLLM_LIMIT_MM_PER_PROMPT")
    os.environ["VLLM_LIMIT_MM_PER_PROMPT"] = "0"

    try:
        yield
    finally:
        AutoImageProcessor.from_pretrained = classmethod(original_func)  # ty: ignore[invalid-assignment]
        if original_mm_limit is not None:
            os.environ["VLLM_LIMIT_MM_PER_PROMPT"] = original_mm_limit
        else:
            os.environ.pop("VLLM_LIMIT_MM_PER_PROMPT", None)


def _prepare_hf_overrides(
    hf_model_config: "PretrainedConfig", model_id: str
) -> dict[str, dict[str, str | int | float] | list[str]]:
    """Prepare Hugging Face overrides for vLLM.

    Args:
        hf_model_config:
            The Hugging Face model configuration.
        model_id:
            The model ID.

    Returns:
        Dictionary of HF overrides.
    """
    hf_overrides: dict[str, dict[str, str | int | float] | list[str]] = {}

    if hf_model_config.architectures:
        remapped = [
            _ARCHITECTURE_ALIASES.get(arch, arch)
            for arch in hf_model_config.architectures
        ]
        if remapped != hf_model_config.architectures:
            log(
                f"Remapping model architectures {hf_model_config.architectures} -> "
                f"{remapped} for vLLM compatibility.",
                level=logging.INFO,
            )
            hf_model_config.architectures = remapped
            hf_overrides["architectures"] = remapped

    rope_parameters_override = _get_rope_parameters_override(
        model_id=model_id, hf_model_config=hf_model_config
    )
    if rope_parameters_override is not None:
        hf_overrides["rope_parameters"] = rope_parameters_override

    return hf_overrides


def _get_rope_parameters_override(
    model_id: str, hf_model_config: "PretrainedConfig"
) -> dict[str, str | int | float] | None:
    """Build a flat ``rope_parameters`` override for OLMo-3 models.

    vLLM's olmo2.py implementation (reused by OLMo-3) expects a flat ``rope_parameters``
    dict with fields like ``rope_theta``, ``rope_type``, ``factor``, etc. However, the
    config schema has evolved:

    1. **Legacy OLMo-3 configs**: Top-level ``rope_theta`` and ``rope_scaling`` fields,
       no ``rope_parameters``. We build a flat dict from these.
    2. **Transformers 5.x OLMo-3 configs**: Nested ``rope_parameters`` containing
       ``full_attention`` and ``sliding_attention`` sub-dicts. We flatten by extracting
       from ``full_attention`` and merging with top-level ``rope_theta``.
    3. **Already-flat OLMo-3 configs**: ``rope_parameters`` is already flat (has
       ``rope_type`` at top level). No override needed.

    The override is only applied to OLMo-3 models (by model_type or architecture).

    Args:
        model_id:
            The model identifier.
        hf_model_config:
            The Hugging Face model configuration.

    Returns:
        A flat rope_parameters dict if the model is OLMo-3 and needs an override;
        otherwise None.
    """
    # Only apply to OLMo-3 models (by model_type or architecture).
    needs_override = getattr(hf_model_config, "model_type", None) == "olmo3" or (
        hf_model_config.architectures
        and "Olmo3ForCausalLM" in hf_model_config.architectures
    )
    if not needs_override:
        return None

    rope_theta = getattr(hf_model_config, "rope_theta", 10000)
    rope_params = getattr(hf_model_config, "rope_parameters", None)

    # Case 1: No rope_parameters at all -> build from legacy top-level rope_scaling
    if rope_params is None:
        rope_scaling = getattr(hf_model_config, "rope_scaling", None) or {}
        rope_parameters: dict[str, str | int | float] = {
            "rope_theta": rope_theta,
            "rope_type": rope_scaling.get("rope_type", "default"),
        }
        for key in [
            "factor",
            "original_max_position_embeddings",
            "attention_factor",
            "beta_fast",
            "beta_slow",
            "short_factor",
            "long_factor",
        ]:
            if key in rope_scaling:
                rope_parameters[key] = rope_scaling[key]

        log_once(
            f"Adding rope_parameters override for model {model_id!r} (legacy): "
            f"{rope_parameters!r}",
            level=logging.DEBUG,
        )
        return rope_parameters

    # Case 2: rope_parameters exists but is nested (Transformers 5.x format)
    # Nested format has full_attention and/or sliding_attention sub-dicts.
    # Already-flat format has rope_type at the top level.
    if "rope_type" in rope_params:
        # Already flat -> no override needed
        return None

    # Nested format -> flatten from full_attention + top-level rope_theta
    full_attention = rope_params.get("full_attention", {})
    if not full_attention:
        # No useful nested data -> no override
        return None

    rope_parameters = {"rope_theta": rope_theta}
    rope_parameters.update(full_attention)

    log_once(
        f"Adding rope_parameters override for model {model_id!r} (nested->flat): "
        f"{rope_parameters!r}",
        level=logging.DEBUG,
    )
    return rope_parameters


def clear_vllm() -> None:
    """Clear the GPU memory used by the vLLM model, enabling re-initialisation."""
    with contextlib.suppress(ValueError):
        destroy_model_parallel()
        destroy_distributed_environment()
    with contextlib.suppress(AssertionError):
        torch.distributed.destroy_process_group()
    clear_memory()


def get_vllm_tokenisation_params(
    tokeniser: Tokeniser, model_config: "ModelConfig"
) -> dict[str, t.Any]:
    """Get the tokenisation parameters for vLLM.

    Args:
        tokeniser:
            The tokeniser.
        model_config:
            The model configuration.

    Returns:
        A dictionary of tokenisation parameters to pass to vLLM.
    """
    if isinstance(tokeniser, MistralCommonTokenizer):
        tokeniser_mode = "mistral"
    elif model_config.param == "slow-tokenizer":
        tokeniser_mode = "slow"
    else:
        tokeniser_mode = "auto"

    if isinstance(tokeniser, MistralCommonTokenizer):
        config_format = "mistral"
    else:
        config_format = "auto"

    if isinstance(tokeniser, MistralCommonTokenizer):
        load_format = "mistral"
    else:
        load_format = "auto"

    return dict(
        tokenizer_mode=tokeniser_mode,
        config_format=config_format,
        load_format=load_format,
    )


def load_tokeniser(
    model_id: str,
    revision: str,
    adapter_base_model_id: str | None,
    trust_remote_code: bool,
    model_max_length: int,
    model_config: "ModelConfig",
    hf_model_config: "PretrainedConfig",
    token: str | None,
) -> Tokeniser:
    """Load the tokeniser.

    Args:
        model_id:
            The model identifier.
        revision:
            The revision of the model.
        adapter_base_model_id:
            The base model ID for the adapter model. Can be None if the model is not an
            adapter model.
        trust_remote_code:
            Whether to trust remote code.
        model_max_length:
            The maximum length of the model.
        model_config:
            The model configuration.
        hf_model_config:
            The Hugging Face model configuration.
        token:
            The Hugging Face API token.

    Returns:
        The loaded tokeniser.

    Raises:
        InvalidModel:
            If the tokeniser could not be loaded.
    """
    revision = revision if adapter_base_model_id is None else "main"
    num_retries = 5
    for _ in range(num_retries):
        try:
            # Mistral instruction-tuned models need a custom tokeniser
            if model_id.startswith("mistralai/") and "base" not in model_id.lower():
                tokeniser = MistralCommonTokenizer.from_pretrained(
                    model_id,
                    padding_side="left",
                    truncation_side="left",
                    model_max_length=model_max_length,
                    token=token,
                )
                break
            tokeniser = AutoTokenizer.from_pretrained(
                model_id,
                revision=revision,
                use_fast=False if model_config.param == "slow-tokenizer" else True,
                trust_remote_code=trust_remote_code,
                padding_side="left",
                truncation_side="left",
                model_max_length=model_max_length,
                cache_dir=model_config.model_cache_dir,
                config=hf_model_config,
                token=token,
                local_files_only=not internet_connection_available(),
            )
            break
        except (json.JSONDecodeError, OSError, TypeError) as e:
            if adapter_base_model_id is None or model_id == adapter_base_model_id:
                raise InvalidModel(
                    f"Could not load tokeniser for model {model_id!r}. The error was "
                    f"{str(e)}."
                ) from e
            log(
                f"Could not load tokeniser for {model_id!r}. Falling back to "
                f"{adapter_base_model_id!r}.",
                level=logging.DEBUG,
            )
            model_id = adapter_base_model_id
        except (TimeoutError, RequestError):
            log(
                f"Couldn't load tokeniser for {model_id!r}. Retrying.",
                level=logging.WARNING,
            )
            sleep(5)
            continue
        except (KeyError, ValueError) as e:
            if _is_mistral_tokeniser_model(
                model_id=model_id, hf_model_config=hf_model_config
            ):
                tokeniser = MistralCommonTokenizer.from_pretrained(
                    model_id,
                    padding_side="left",
                    truncation_side="left",
                    model_max_length=model_max_length,
                    token=token,
                )
                break
            raise InvalidModel(
                f"Could not load tokeniser for model {model_id!r}. The error was "
                f"{str(e)}."
            ) from e
    else:
        raise InvalidModel(
            f"Could not load tokeniser for model {model_id!r} after {num_retries} "
            "attempts."
        )

    # Ensure that BOS, EOS and PAD tokens are set
    if not isinstance(tokeniser, MistralCommonTokenizer):
        if not isinstance(
            tokeniser, TokenizersBackend | SentencePieceBackend | PythonBackend
        ):
            raise InvalidModel(
                f"Unknown tokenizer type encountered: {tokeniser}. Please report this "
                "bug at https://github.com/EuroEval/EuroEval/issues."
            )
        tokeniser.bos_token, tokeniser.bos_token_id = get_bos_token(tokeniser=tokeniser)
        tokeniser.eos_token, tokeniser.eos_token_id = get_eos_token(tokeniser=tokeniser)
        tokeniser.pad_token, tokeniser.pad_token_id = get_pad_token(tokeniser=tokeniser)

    return tokeniser


def _is_mistral_tokeniser_model(
    model_id: str, hf_model_config: "PretrainedConfig"
) -> bool:
    """Determine whether a model should use the Mistral common tokeniser.

    Used as a fallback when ``AutoTokenizer.from_pretrained`` fails, to decide whether
    to retry with ``MistralCommonTokenizer``. The decision is based on the model's
    identity rather than the error message, since the error raised by
    ``MistralCommonBackend.from_pretrained`` mentions "MistralCommonBackend", which
    would otherwise match non-Mistral models whose tokeniser loading happens to fail.

    Args:
        model_id:
            The model identifier.
        hf_model_config:
            The Hugging Face model configuration.

    Returns:
        Whether the model should be loaded with the Mistral common tokeniser.
    """
    # Base models do not use the mistral-common tokeniser, so we never fall back
    # to it for them regardless of their model type or architectures. This
    # includes IDs containing "base" and versioned base models like
    # mistralai/Mistral-7B-v0.1 which lack a chat template. Instruction-tuned
    # models are exempt from this check.
    model_name = model_id.rsplit("/", 1)[-1].lower()
    if "instruct" not in model_name and (
        "base" in model_name or re.search(r"-v\d+\.\d+$", model_name)
    ):
        return False
    if model_id.startswith("mistralai/"):
        return True
    if getattr(hf_model_config, "model_type", None) == "mistral":
        return True
    architectures = getattr(hf_model_config, "architectures", None) or []
    return any("Mistral" in architecture for architecture in architectures)
