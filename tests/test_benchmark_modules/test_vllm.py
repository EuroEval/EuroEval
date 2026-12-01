"""Unit tests for the `vllm` module."""

import copy
import dataclasses
import importlib.util
import json
import shutil
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.version
from transformers.models.auto.image_processing_auto import AutoImageProcessor

from euroeval.benchmark_modules import vllm as vllm_module
from euroeval.benchmark_modules.vllm import (
    VLLMModel,
    _is_mistral_tokeniser_model,
    _moe_aligned_tensor_parallel_size,
    _safe_batch_decode,
    _skip_image_processor_context,
    compute_token_budget,
    load_model,
)
from euroeval.bpc_scoring import compute_bpc_scores
from euroeval.constants import MAX_CONTEXT_LENGTH, REASONING_MAX_TOKENS
from euroeval.data_models import BenchmarkConfig, DatasetConfig, ModelConfig
from euroeval.enums import GenerativeType, TaskGroup
from euroeval.exceptions import InvalidBenchmark, InvalidModel, NeedsSystemDependency
from euroeval.generation_utils import apply_prompt
from euroeval.string_utils import find_label_logprob_start


class TestComputeBPCFromPromptLogprobs:
    """Tests for `compute_bpc_scores` using prompt_logprobs."""

    @staticmethod
    def _lp(value: float) -> float:
        """Return a logprob value (natural log).

        Args:
            value: The log probability value.

        Returns:
            The same value (for compatibility with dict-based logprobs).
        """
        return value

    def test_answer_char_counts_override_denominator(self) -> None:
        """An explicit ``answer_char_counts`` is used as the denominator.

        Mirrors NER, where the bits are divided by the entity-text character count
        rather than the full serialised-answer length.
        """
        tokeniser = MagicMock()

        prompt = "Q: Is this true? A: yes"
        answer = "yes"
        prompt_logprobs = [None, {2: -0.1}, {3: -0.2}, {4: -0.693}]  # "yes"
        mock_output = self._create_mock_output(prompt, prompt_logprobs, [1, 2, 3, 4])
        tokeniser.encode.side_effect = lambda text, add_special_tokens=False: (
            [1, 2, 3, 4] if "yes" in text else [1, 2, 3]
        )

        bpc_scores = compute_bpc_scores(
            raw_outputs=[mock_output],
            prompts=[prompt],
            answer_texts=[answer],
            answer_start_indices=[3],
            tokeniser=tokeniser,
            # Divide by 1 character instead of len("yes") == 3.
            answer_char_counts=[1],
        )

        # BPC = -log2(exp(-0.693)) / 1 = 1.0 / 1 ≈ 1.0 (3x the len-based 0.333).
        assert len(bpc_scores) == 1
        assert abs(bpc_scores[0] - 1.0) < 0.01

    @staticmethod
    def _create_mock_output(
        prompt: str,
        prompt_logprobs: list[dict[int, float] | None],
        prompt_token_ids: list[int],
    ) -> MagicMock:
        """Create a mock vLLM output with prompt_logprobs.

        Args:
            prompt: The prompt text.
            prompt_logprobs: List of logprob dicts (or None) per token position.
            prompt_token_ids: The token ids vLLM scored, aligned with prompt_logprobs.

        Returns:
            A MagicMock with prompt, prompt_logprobs and prompt_token_ids attributes.
        """
        output = MagicMock()
        output.prompt = prompt
        output.prompt_logprobs = prompt_logprobs
        output.prompt_token_ids = prompt_token_ids
        return output

    def test_basic_bpc_computation(self) -> None:
        """Test basic BPC computation with simple prompt_logprobs.

        Given a prompt where we know the answer portion and logprobs,
        verify the BPC score is computed correctly.
        """
        # Mock tokeniser
        tokeniser = MagicMock()
        tokeniser.encode.side_effect = (
            lambda text, add_special_tokens=False: (
                [
                    10,  # "Hello"
                    11,  # " world"
                    12,  # "!"
                    13,  # " The"
                    14,  # " answer"
                    15,  # " is"
                    16,  # " yes"
                ][0 : len(text.split())]
                if text
                else []
            )
        )

        # Simulate prompt: "Hello world! The answer is yes"
        # Answer: "yes" (last token)
        # Suppose logprob for "yes" (token 16) is -0.693 (log(0.5))
        prompt = "Hello world! The answer is yes"
        answer = "yes"

        # Create mock prompt_logprobs (one per token, first is None)
        # Positions: [None, {11: lp}, {12: lp}, {13: lp}, {14: lp}, {15: lp}, {16: lp}]
        prompt_logprobs = [
            None,
            {11: -0.1},
            {12: -0.2},
            {13: -0.3},
            {14: -0.4},
            {15: -0.5},
            {16: -0.693},  # log(0.5) ≈ -0.693
        ]

        mock_output = self._create_mock_output(
            prompt, prompt_logprobs, [10, 11, 12, 13, 14, 15, 16]
        )

        # Tokeniser should return 7 tokens for full prompt
        tokeniser.encode.return_value = [10, 11, 12, 13, 14, 15, 16]
        # For prompt without answer ("Hello world! The answer is ")
        tokeniser.encode.side_effect = lambda text, add_special_tokens=False: (
            [10, 11, 12, 13, 14, 15, 16] if "yes" in text else [10, 11, 12, 13, 14, 15]
        )

        bpc_scores = compute_bpc_scores(
            raw_outputs=[mock_output],
            prompts=[prompt],
            answer_texts=[answer],
            answer_start_indices=[6],  # 6 tokens before "yes"
            tokeniser=tokeniser,
        )

        # BPC = -log2(0.5) / len("yes") = 1.0 / 3 ≈ 0.333
        assert len(bpc_scores) == 1
        assert abs(bpc_scores[0] - (1.0 / 3)) < 0.01

    def test_left_truncated_prefix_still_aligns_answer(self) -> None:
        """The answer is found by counting back from the end of the scored tokens.

        Simulates a prompt whose prefix was left-truncated to fit the context window:
        the full prompt is 6 tokens (answer_start_idx=5), but vLLM only scored the last
        3 tokens with the answer preserved at the end. Anchoring from the front would
        index past the truncated sequence and collapse to infinity; anchoring from the
        back recovers the answer regardless.
        """
        tokeniser = MagicMock()
        # The full (untruncated) prompt encodes to 6 tokens; the answer is the last one.
        tokeniser.encode.side_effect = lambda text, add_special_tokens=False: [
            10,
            11,
            12,
            13,
            14,
            16,
        ]

        prompt = "A B C D E yes"
        answer = "yes"
        # vLLM scored only the last 3 tokens (prefix truncated from the left).
        prompt_logprobs = [None, {14: -0.2}, {16: -0.693}]  # log(0.5) ≈ -0.693
        mock_output = self._create_mock_output(prompt, prompt_logprobs, [13, 14, 16])

        bpc_scores = compute_bpc_scores(
            raw_outputs=[mock_output],
            prompts=[prompt],
            answer_texts=[answer],
            answer_start_indices=[5],  # would overflow the 3-token scored sequence
            tokeniser=tokeniser,
        )

        # BPC = -log2(0.5) / len("yes") = 1.0 / 3 ≈ 0.333 (finite, not inf).
        assert len(bpc_scores) == 1
        assert abs(bpc_scores[0] - (1.0 / 3)) < 0.01

    def test_multiple_samples(self) -> None:
        """Test BPC computation for multiple samples."""
        tokeniser = MagicMock()

        # Sample 1: answer "yes" with logprob -0.693 (log(0.5))
        prompt1 = "Q: Is this true? A: yes"
        answer1 = "yes"
        prompt_logprobs1 = [
            None,
            {2: -0.1},
            {3: -0.2},
            {4: -0.693},  # "yes"
        ]

        # Sample 2: answer "no" with logprob -1.609 (log(0.2))
        prompt2 = "Q: Is this true? A: no"
        answer2 = "no"
        prompt_logprobs2 = [
            None,
            {5: -0.3},
            {6: -0.4},
            {7: -1.609},  # "no"
        ]

        mock_output1 = self._create_mock_output(prompt1, prompt_logprobs1, [1, 2, 3, 4])
        mock_output2 = self._create_mock_output(prompt2, prompt_logprobs2, [1, 5, 6, 7])

        # Setup tokeniser
        tokeniser.encode.side_effect = lambda text, add_special_tokens=False: (
            [1, 2, 3, 4]
            if "yes" in text
            else [1, 5, 6, 7]
            if "no" in text
            else [1, 2, 3]
            if answer1 in text
            else [1, 5, 6]
        )

        bpc_scores = compute_bpc_scores(
            raw_outputs=[mock_output1, mock_output2],
            prompts=[prompt1, prompt2],
            answer_texts=[answer1, answer2],
            answer_start_indices=[3, 3],  # answer at token 3 for both
            tokeniser=tokeniser,
        )

        assert len(bpc_scores) == 2
        # Sample 1: BPC = -log2(exp(-0.693)) / 3 = 0.693/ln(2) / 3 ≈ 0.333
        assert abs(bpc_scores[0] - (0.693 / 0.693 / 3)) < 0.01
        # Sample 2: BPC = -log2(exp(-1.609)) / 2 = 1.609/ln(2) / 2 ≈ 1.16
        assert abs(bpc_scores[1] - (1.609 / 0.693 / 2)) < 0.01

    def test_null_prompt_logprobs_returns_inf(self) -> None:
        """Test that None prompt_logprobs returns infinite BPC (worst score)."""
        tokeniser = MagicMock()

        mock_output = MagicMock()
        mock_output.prompt = "test"
        mock_output.prompt_logprobs = None

        bpc_scores = compute_bpc_scores(
            raw_outputs=[mock_output],
            prompts=["test"],
            answer_texts=["answer"],
            answer_start_indices=[0],  # answer starts at token 0
            tokeniser=tokeniser,
        )

        assert bpc_scores == [float("inf")]


class TestComputeTokenBudget:
    """Tests for `compute_token_budget`.

    Regression tests for the bug where a model whose context window could not fit
    both the prompt and the dataset's full generation budget (e.g. a 2,048-token
    model on IFEval, which reserves 2,048 generation tokens) had its prompt budget
    collapse to a single token, causing truncation to fail.
    """

    def test_large_context_keeps_full_generation_budget(self) -> None:
        """A model with ample context reserves the full generation budget."""
        generation_budget, max_tokens_per_prompt = compute_token_budget(
            model_max_length=MAX_CONTEXT_LENGTH, max_generated_tokens=2048
        )
        assert generation_budget == 2048
        assert max_tokens_per_prompt == MAX_CONTEXT_LENGTH - 2048

    def test_model_max_length_capped_at_max_context_length(self) -> None:
        """The context length is capped at MAX_CONTEXT_LENGTH."""
        generation_budget, max_tokens_per_prompt = compute_token_budget(
            model_max_length=10 * MAX_CONTEXT_LENGTH, max_generated_tokens=2048
        )
        assert generation_budget == 2048
        assert max_tokens_per_prompt == MAX_CONTEXT_LENGTH - 2048

    def test_small_context_shrinks_generation_budget(self) -> None:
        """A model whose context equals the generation budget keeps prompt room.

        The generation budget is shrunk to half the context so the prompt is not
        truncated down to (nearly) nothing.
        """
        generation_budget, max_tokens_per_prompt = compute_token_budget(
            model_max_length=2048, max_generated_tokens=2048
        )
        assert generation_budget == 1024
        assert max_tokens_per_prompt == 1024

    def test_too_small_context_raises(self) -> None:
        """A context too small to fit any prompt raises a clear benchmark error."""
        with pytest.raises(InvalidBenchmark):
            compute_token_budget(model_max_length=1, max_generated_tokens=2048)


class TestIsMistralTokeniserModel:
    """Tests for the `_is_mistral_tokeniser_model` helper function."""

    @pytest.mark.parametrize(
        ("model_id", "model_type", "architectures", "expected"),
        [
            ("some-user/MyModel", "llama", ["MistralForCausalLM"], True),
            (
                "mistralai/Mistral-7B-Base-2412",
                "mistral",
                ["MistralForCausalLM"],
                False,
            ),
            ("mistralai/Mistral-7B-Instruct-v0.3", "llama", ["LlamaForCausalLM"], True),
            ("mistralai/Mistral-7B-v0.1", "mistral", ["MistralForCausalLM"], False),
            ("some-user/MyMistralModel", "mistral", None, True),
            ("gordicaleksa/SlovenianGPT", "gpt2", ["GPT2LMHeadModel"], False),
        ],
        ids=[
            "architecture",
            "mistralai-base",
            "mistralai-instruct",
            "versioned-base",
            "model-type",
            "community-model",
        ],
    )
    def test_detection_cases(
        self,
        model_id: str,
        model_type: str,
        architectures: list[str] | None,
        expected: bool,
    ) -> None:
        """Mistral detection distinguishes architectures and model IDs.

        Args:
            model_id:
                Model identifier used by the test.
            model_type:
                Model type supplied to the test.
            architectures:
                Architectures supplied to the test.
            expected:
                Expected value for this test case.
        """
        config = MagicMock()
        config.model_type = model_type
        config.architectures = architectures
        assert (
            _is_mistral_tokeniser_model(model_id=model_id, hf_model_config=config)
            is expected
        )


class TestLoadModelImageProcessorRetry:
    """Tests that load_model retries with _skip_image_processor_context on OSError.

    Regression for: IMISLab/Maistros-8B-Instruct-4bit and similar models where
    LLM() raises OSError("Can't load image processor ...") because the model repo
    has no preprocessor_config.json.  Before the fix this propagated as InvalidModel;
    after the fix load_model retries once inside _skip_image_processor_context and
    succeeds for text-only inference.
    """

    def test_load_model_raises_invalid_model_when_retry_also_fails(
        self, model_config: ModelConfig, benchmark_config: BenchmarkConfig
    ) -> None:
        """load_model raises InvalidModel when both attempts fail.

        Args:
            model_config:
                Model configuration exercised by the test.
            benchmark_config:
                Benchmark configuration exercised by the test.
        """
        mock_hf_model_config = MagicMock(spec=["dtype", "architectures"])
        mock_hf_model_config.dtype = torch.float16
        mock_hf_model_config.architectures = None
        mock_tokeniser = MagicMock()
        mock_vllm_module = MagicMock()
        mock_vllm_module.config = MagicMock(spec=[])

        def _always_fail(**kwargs: object) -> object:
            """Always fail for this test.

            Args:
                kwargs:
                    Kwargs supplied to the test.

            Raises:
                OSError:
                    If the simulated operation fails.
            """
            raise OSError(
                "Can't load image processor for 'test-model/4bit'. "
                "If you were trying to load it from 'https://huggingface.co/models',"
                " make sure you don't have a local directory with the same name."
            )

        with (
            patch(
                "euroeval.benchmark_modules.vllm.LLM",
                side_effect=_always_fail,
                create=True,
            ),
            patch(
                "euroeval.benchmark_modules.vllm.vllm",
                new=mock_vllm_module,
                create=True,
            ),
            patch("euroeval.benchmark_modules.vllm.clear_vllm"),
            patch(
                "euroeval.benchmark_modules.vllm.select_backend_and_parallelism",
                return_value=("mp", 1, 1),
            ),
            patch(
                "euroeval.benchmark_modules.vllm.internet_connection_available",
                return_value=True,
            ),
            patch(
                "euroeval.benchmark_modules.vllm.get_vllm_tokenisation_params",
                return_value={},
            ),
        ):
            with pytest.raises(InvalidModel):
                load_model(
                    model_config=model_config,
                    benchmark_config=benchmark_config,
                    attention_backend=None,
                    generative_type=GenerativeType.INSTRUCTION_TUNED,
                    true_max_model_len=4096,
                    tokeniser=mock_tokeniser,
                    hf_model_config=mock_hf_model_config,
                )

    def test_load_model_retries_on_missing_image_processor(
        self, model_config: ModelConfig, benchmark_config: BenchmarkConfig
    ) -> None:
        """load_model succeeds when LLM() raises the image-processor OSError once.

        Args:
            model_config:
                Model configuration exercised by the test.
            benchmark_config:
                Benchmark configuration exercised by the test.
        """
        mock_llm_instance = MagicMock()
        mock_hf_model_config = MagicMock(spec=["dtype", "architectures"])
        mock_hf_model_config.dtype = torch.float16
        mock_hf_model_config.architectures = None
        mock_tokeniser = MagicMock()
        mock_vllm_module = MagicMock()
        mock_vllm_module.config = MagicMock(spec=[])

        call_count = [0]

        def _llm_constructor(**kwargs: object) -> object:
            """Llm constructor for this test.

            Args:
                kwargs:
                    Kwargs supplied to the test.

            Returns:
                The value returned by the test helper.

            Raises:
                OSError:
                    If the simulated operation fails.
            """
            call_count[0] += 1
            if call_count[0] == 1:
                raise OSError(
                    "Can't load image processor for 'test-model/4bit'. "
                    "If you were trying to load it from 'https://huggingface.co/models',"
                    " make sure you don't have a local directory with the same name. "
                    "Otherwise, make sure the path contains a preprocessor_config.json"
                    " file."
                )
            return mock_llm_instance

        with (
            patch(
                "euroeval.benchmark_modules.vllm.LLM",
                side_effect=_llm_constructor,
                create=True,
            ),
            patch(
                "euroeval.benchmark_modules.vllm.vllm",
                new=mock_vllm_module,
                create=True,
            ),
            patch("euroeval.benchmark_modules.vllm.clear_vllm"),
            patch(
                "euroeval.benchmark_modules.vllm.select_backend_and_parallelism",
                return_value=("mp", 1, 1),
            ),
            patch(
                "euroeval.benchmark_modules.vllm.internet_connection_available",
                return_value=True,
            ),
            patch(
                "euroeval.benchmark_modules.vllm.get_vllm_tokenisation_params",
                return_value={},
            ),
        ):
            result = load_model(
                model_config=model_config,
                benchmark_config=benchmark_config,
                attention_backend=None,
                generative_type=GenerativeType.INSTRUCTION_TUNED,
                true_max_model_len=4096,
                tokeniser=mock_tokeniser,
                hf_model_config=mock_hf_model_config,
            )

        assert call_count[0] == 2, "LLM should be called twice: first attempt + retry"
        assert result is mock_llm_instance


class TestLoadModelMaxModelLen:
    """Tests that load_model passes the correct max_model_len to LLM.

    The max_model_len should be capped at MAX_CONTEXT_LENGTH + REASONING_MAX_TOKENS for
    reasoning models, and at MAX_CONTEXT_LENGTH for all other model types.
    """

    @pytest.mark.parametrize(
        argnames=["generative_type", "true_max_model_len", "expected_max_model_len"],
        argvalues=[
            (
                GenerativeType.REASONING,
                MAX_CONTEXT_LENGTH + REASONING_MAX_TOKENS + 1_000,
                MAX_CONTEXT_LENGTH + REASONING_MAX_TOKENS,
            ),
            (GenerativeType.REASONING, 100, 100),
            (
                GenerativeType.INSTRUCTION_TUNED,
                MAX_CONTEXT_LENGTH + 1_000,
                MAX_CONTEXT_LENGTH,
            ),
            (GenerativeType.INSTRUCTION_TUNED, 100, 100),
            (GenerativeType.BASE, MAX_CONTEXT_LENGTH + 1_000, MAX_CONTEXT_LENGTH),
        ],
        ids=[
            "reasoning_model_large_context",
            "reasoning_model_small_context",
            "instruction_tuned_model_large_context",
            "instruction_tuned_model_small_context",
            "base_model_large_context",
        ],
    )
    def test_load_model_passes_correct_max_model_len_to_llm(
        self,
        generative_type: GenerativeType,
        true_max_model_len: int,
        expected_max_model_len: int,
        model_config: ModelConfig,
        benchmark_config: BenchmarkConfig,
    ) -> None:
        """Test that load_model passes the correct max_model_len to LLM.

        For reasoning models, max_model_len is capped at
        MAX_CONTEXT_LENGTH + REASONING_MAX_TOKENS; for all other types it is capped at
        MAX_CONTEXT_LENGTH. When the model's true max length is smaller than the cap,
        the true max length is used instead.

        Args:
            generative_type:
                Generative type supplied to the test.
            true_max_model_len:
                True max model len supplied to the test.
            expected_max_model_len:
                Expected max model len for this case.
            model_config:
                Model configuration exercised by the test.
            benchmark_config:
                Benchmark configuration exercised by the test.
        """
        mock_llm_instance = MagicMock()
        mock_hf_model_config = MagicMock(spec=["dtype", "architectures"])
        mock_hf_model_config.dtype = torch.float16
        mock_tokeniser = MagicMock()

        # Build a minimal mock for the vllm module so that vllm.config is accessible
        # inside load_model without requiring vllm to be installed.
        mock_vllm_module = MagicMock()
        mock_vllm_module.config = MagicMock(spec=[])  # no 'attention' attribute

        with (
            patch(
                "euroeval.benchmark_modules.vllm.LLM",
                return_value=mock_llm_instance,
                create=True,
            ) as mock_llm_cls,
            patch(
                "euroeval.benchmark_modules.vllm.vllm",
                new=mock_vllm_module,
                create=True,
            ),
            patch("euroeval.benchmark_modules.vllm.clear_vllm"),
            patch(
                "euroeval.benchmark_modules.vllm.select_backend_and_parallelism",
                return_value=("mp", 1, 1),
            ),
            patch(
                "euroeval.benchmark_modules.vllm.internet_connection_available",
                return_value=True,
            ),
            patch(
                "euroeval.benchmark_modules.vllm.get_vllm_tokenisation_params",
                return_value={},
            ),
        ):
            load_model(
                model_config=model_config,
                benchmark_config=benchmark_config,
                attention_backend=None,
                generative_type=generative_type,
                true_max_model_len=true_max_model_len,
                tokeniser=mock_tokeniser,
                hf_model_config=mock_hf_model_config,
            )

        mock_llm_cls.assert_called_once()
        call_kwargs = mock_llm_cls.call_args.kwargs
        assert call_kwargs["max_model_len"] == expected_max_model_len
        assert call_kwargs["language_model_only"] is True
        assert call_kwargs["chat_template"] == "{{ messages[0]['content'] }}"


class TestLoadModelMultimodalBudgetRetry:
    """Tests that load_model retries on multimodal budget errors.

    Regression for: Mistral3 and similar models with multimodal architectures that
    raise multimodal budget errors during initialisation. Before the fix this
    propagated as InvalidModel; after the fix load_model retries once with multimodal
    inputs disabled and succeeds for text-only inference.
    """

    def test_load_model_raises_invalid_model_when_multimodal_retry_also_fails(
        self, model_config: ModelConfig, benchmark_config: BenchmarkConfig
    ) -> None:
        """load_model raises InvalidModel when multimodal retry also fails.

        Args:
            model_config:
                Model configuration exercised by the test.
            benchmark_config:
                Benchmark configuration exercised by the test.
        """
        mock_hf_model_config = MagicMock(spec=["dtype", "architectures"])
        mock_hf_model_config.dtype = torch.float16
        mock_hf_model_config.architectures = ["Mistral3ForConditionalGeneration"]
        mock_tokeniser = MagicMock()
        mock_vllm_module = MagicMock()
        mock_vllm_module.config = MagicMock(spec=[])

        def _always_fail(**kwargs: object) -> object:
            """Always fail for this test.

            Args:
                kwargs:
                    Kwargs supplied to the test.

            Raises:
                RuntimeError:
                    If the simulated operation fails.
            """
            raise RuntimeError(
                "Failed to initialize model: multimodal budget exceeded. "
                "MM input not allowed when limit_mm_per_prompt is not set."
            )

        with (
            patch(
                "euroeval.benchmark_modules.vllm.LLM",
                side_effect=_always_fail,
                create=True,
            ),
            patch(
                "euroeval.benchmark_modules.vllm.vllm",
                new=mock_vllm_module,
                create=True,
            ),
            patch("euroeval.benchmark_modules.vllm.clear_vllm"),
            patch(
                "euroeval.benchmark_modules.vllm.select_backend_and_parallelism",
                return_value=("mp", 1, 1),
            ),
            patch(
                "euroeval.benchmark_modules.vllm.internet_connection_available",
                return_value=True,
            ),
            patch(
                "euroeval.benchmark_modules.vllm.get_vllm_tokenisation_params",
                return_value={},
            ),
        ):
            with pytest.raises(InvalidModel):
                load_model(
                    model_config=model_config,
                    benchmark_config=benchmark_config,
                    attention_backend=None,
                    generative_type=GenerativeType.INSTRUCTION_TUNED,
                    true_max_model_len=4096,
                    tokeniser=mock_tokeniser,
                    hf_model_config=mock_hf_model_config,
                )

    def test_load_model_retries_on_multimodal_budget_error(
        self, model_config: ModelConfig, benchmark_config: BenchmarkConfig
    ) -> None:
        """load_model succeeds when LLM() raises a multimodal budget error once.

        Args:
            model_config:
                Model configuration exercised by the test.
            benchmark_config:
                Benchmark configuration exercised by the test.
        """
        mock_llm_instance = MagicMock()
        mock_hf_model_config = MagicMock(spec=["dtype", "architectures"])
        mock_hf_model_config.dtype = torch.float16
        mock_hf_model_config.architectures = ["Mistral3ForConditionalGeneration"]
        mock_tokeniser = MagicMock()
        mock_vllm_module = MagicMock()
        mock_vllm_module.config = MagicMock(spec=[])

        call_count = [0]

        def _llm_constructor(**kwargs: object) -> object:
            """Llm constructor for this test.

            Args:
                kwargs:
                    Kwargs supplied to the test.

            Returns:
                The value returned by the test helper.

            Raises:
                RuntimeError:
                    If the simulated operation fails.
            """
            call_count[0] += 1
            if call_count[0] == 1:
                raise RuntimeError(
                    "Failed to initialize model: multimodal budget exceeded. "
                    "MM input not allowed when limit_mm_per_prompt is not set."
                )
            return mock_llm_instance

        with (
            patch(
                "euroeval.benchmark_modules.vllm.LLM",
                side_effect=_llm_constructor,
                create=True,
            ),
            patch(
                "euroeval.benchmark_modules.vllm.vllm",
                new=mock_vllm_module,
                create=True,
            ),
            patch("euroeval.benchmark_modules.vllm.clear_vllm"),
            patch(
                "euroeval.benchmark_modules.vllm.select_backend_and_parallelism",
                return_value=("mp", 1, 1),
            ),
            patch(
                "euroeval.benchmark_modules.vllm.internet_connection_available",
                return_value=True,
            ),
            patch(
                "euroeval.benchmark_modules.vllm.get_vllm_tokenisation_params",
                return_value={},
            ),
        ):
            result = load_model(
                model_config=model_config,
                benchmark_config=benchmark_config,
                attention_backend=None,
                generative_type=GenerativeType.INSTRUCTION_TUNED,
                true_max_model_len=4096,
                tokeniser=mock_tokeniser,
                hf_model_config=mock_hf_model_config,
            )

        assert call_count[0] == 2, "LLM should be called twice: first attempt + retry"
        assert result is mock_llm_instance


class TestMacCpuFallbackCheck:
    """Tests for refusing vLLM's CPU platform on macOS."""

    def test_linux_does_not_consult_the_platform(
        self,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        benchmark_config: BenchmarkConfig,
    ) -> None:
        """Leave non-macOS hosts unchanged, even on vLLM's CPU platform.

        Args:
            model_config:
                Model configuration exercised by the test.
            dataset_config:
                Dataset configuration exercised by the test.
            benchmark_config:
                Benchmark configuration exercised by the test.
        """
        platform = MagicMock()
        platform.is_cpu.return_value = True
        with pytest.raises(_ReachedNextStep):
            self._construct(
                model_config=model_config,
                dataset_config=dataset_config,
                benchmark_config=benchmark_config,
                platform_name="linux",
                platform=platform,
            )
        platform.is_cpu.assert_not_called()

    @staticmethod
    def _construct(
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        benchmark_config: BenchmarkConfig,
        platform_name: str,
        platform: MagicMock,
    ) -> None:
        """Construct a vLLM model up to the step after the macOS check.

        Args:
            model_config:
                Model configuration exercised by the test.
            dataset_config:
                Dataset configuration exercised by the test.
            benchmark_config:
                Benchmark configuration exercised by the test.
            platform_name:
                Value for ``sys.platform``.
            platform:
                Stand-in for vLLM's resolved platform.
        """
        original_find_spec = importlib.util.find_spec

        def mock_find_spec(name: str) -> object:
            """Report vLLM as installed.

            Args:
                name:
                    Name supplied to the test.

            Returns:
                The value returned by the test helper.
            """
            if name == "vllm":
                return MagicMock()
            return original_find_spec(name)

        with (
            patch("importlib.util.find_spec", side_effect=mock_find_spec),
            patch.object(torch.cuda, "is_available", return_value=False),
            patch.object(vllm_module, "sys", SimpleNamespace(platform=platform_name)),
            patch.object(vllm_module, "current_platform", platform),
            patch.object(
                vllm_module, "raise_if_wrong_params", side_effect=_ReachedNextStep
            ),
        ):
            VLLMModel(
                model_config=model_config,
                dataset_config=dataset_config,
                benchmark_config=benchmark_config,
                log_metadata=False,
            )

    def test_macos_cpu_platform_raises(
        self,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        benchmark_config: BenchmarkConfig,
    ) -> None:
        """Refuse to evaluate when vLLM selected its CPU platform on macOS.

        Args:
            model_config:
                Model configuration exercised by the test.
            dataset_config:
                Dataset configuration exercised by the test.
            benchmark_config:
                Benchmark configuration exercised by the test.
        """
        platform = MagicMock()
        platform.is_cpu.return_value = True
        with pytest.raises(NeedsSystemDependency, match="vllm-metal"):
            self._construct(
                model_config=model_config,
                dataset_config=dataset_config,
                benchmark_config=benchmark_config,
                platform_name="darwin",
                platform=platform,
            )

    def test_macos_metal_platform_continues(
        self,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        benchmark_config: BenchmarkConfig,
    ) -> None:
        """Continue initialising when vLLM selected a GPU platform on macOS.

        Args:
            model_config:
                Model configuration exercised by the test.
            dataset_config:
                Dataset configuration exercised by the test.
            benchmark_config:
                Benchmark configuration exercised by the test.
        """
        platform = MagicMock()
        platform.is_cpu.return_value = False
        with pytest.raises(_ReachedNextStep):
            self._construct(
                model_config=model_config,
                dataset_config=dataset_config,
                benchmark_config=benchmark_config,
                platform_name="darwin",
                platform=platform,
            )
        platform.is_cpu.assert_called_once_with()


class TestMoeAlignedTensorParallelSize:
    """Tests for `_moe_aligned_tensor_parallel_size`.

    Regression for: all-MoE models such as ``JetBrains/Mellum2-12B-A2.5B-Base`` whose
    ``moe_intermediate_size`` (896) is not a multiple of 128 once sharded across the
    requested number of GPUs. The fused MoE kernels (notably on Blackwell GPUs) reject
    such shards during memory profiling, and that error never reaches the caller, so the
    tensor parallel size must be reduced up front to keep the shard 128-aligned.
    """

    @pytest.mark.parametrize(
        ("tensor_parallel_size", "config_kind", "expert_size", "expected"),
        [
            (4, "missing", None, 4),
            (2, "moe", 896, 1),
            (4, "non-moe", None, 4),
            (2, "moe", 1024, 2),
            (1, "moe", 896, 1),
        ],
        ids=["missing-config", "unaligned", "non-moe", "aligned", "single-gpu"],
    )
    def test_alignment_cases(
        self,
        tensor_parallel_size: int,
        config_kind: str,
        expert_size: int | None,
        expected: int,
    ) -> None:
        """MoE alignment preserves valid sizes and reduces invalid shards.

        Args:
            tensor_parallel_size:
                Tensor parallel size supplied to the test.
            config_kind:
                Config kind supplied to the test.
            expert_size:
                Expert size supplied to the test.
            expected:
                Expected value for this test case.
        """
        if config_kind == "missing":
            hf_model_config = None
        elif config_kind == "non-moe":
            hf_model_config = MagicMock(spec=[])
        else:
            hf_model_config = MagicMock(spec=["moe_intermediate_size"])
            hf_model_config.moe_intermediate_size = expert_size

        assert (
            _moe_aligned_tensor_parallel_size(tensor_parallel_size, hf_model_config)
            == expected
        )


class TestNvccCheck:
    """Tests for the nvcc system-dependency check in VLLMModel.__init__."""

    @pytest.mark.parametrize(
        argnames=["cuda_available", "hip_version", "nvcc_path", "needs_nvcc"],
        argvalues=[
            (True, None, None, True),
            (True, "5.7.0", None, False),
            (False, None, None, False),
            (True, None, "/usr/bin/nvcc", False),
        ],
        ids=[
            "NVIDIA CUDA without nvcc needs nvcc",
            "ROCm without nvcc does not need nvcc",
            "No CUDA without nvcc does not need nvcc",
            "NVIDIA CUDA with nvcc does not need nvcc",
        ],
    )
    def test_nvcc_check_condition(
        self,
        cuda_available: bool,
        hip_version: str | None,
        nvcc_path: str | None,
        needs_nvcc: bool,
    ) -> None:
        """Test the condition used in the nvcc system-dependency check.

        The check should require nvcc only when CUDA is available on a non-ROCm
        (i.e. NVIDIA) build and nvcc is missing from PATH.

        Args:
            cuda_available:
                Cuda available supplied to the test.
            hip_version:
                Hip version supplied to the test.
            nvcc_path:
                Nvcc path supplied to the test.
            needs_nvcc:
                Needs nvcc supplied to the test.
        """
        with (
            patch.object(torch.cuda, "is_available", return_value=cuda_available),
            patch.object(torch.version, "hip", new=hip_version),
            patch.object(shutil, "which", return_value=nvcc_path),
        ):
            condition = (
                torch.cuda.is_available()
                and torch.version.hip is None
                and shutil.which("nvcc") is None
            )

        assert condition == needs_nvcc

    def test_nvcc_check_raises_on_nvidia_without_nvcc(
        self,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        benchmark_config: BenchmarkConfig,
    ) -> None:
        """Test that NeedsSystemDependency is raised on NVIDIA CUDA without nvcc.

        Args:
            model_config:
                Model configuration exercised by the test.
            dataset_config:
                Dataset configuration exercised by the test.
            benchmark_config:
                Benchmark configuration exercised by the test.
        """
        original_find_spec = importlib.util.find_spec

        def mock_find_spec(name: str) -> object:
            """Mock find spec for this test.

            Args:
                name:
                    Name supplied to the test.

            Returns:
                The value returned by the test helper.
            """
            if name == "vllm":
                return MagicMock()
            return original_find_spec(name)

        with (
            patch("importlib.util.find_spec", side_effect=mock_find_spec),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.version, "hip", new=None),
            patch.object(shutil, "which", return_value=None),
        ):
            with pytest.raises(NeedsSystemDependency):
                VLLMModel(
                    model_config=model_config,
                    dataset_config=dataset_config,
                    benchmark_config=benchmark_config,
                    log_metadata=False,
                )

    def test_nvcc_check_skipped_on_rocm(
        self,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        benchmark_config: BenchmarkConfig,
    ) -> None:
        """Test that NeedsSystemDependency is not raised on ROCm without nvcc.

        Args:
            model_config:
                Model configuration exercised by the test.
            dataset_config:
                Dataset configuration exercised by the test.
            benchmark_config:
                Benchmark configuration exercised by the test.
        """
        original_find_spec = importlib.util.find_spec

        def mock_find_spec(name: str) -> object:
            """Mock find spec for this test.

            Args:
                name:
                    Name supplied to the test.

            Returns:
                The value returned by the test helper.
            """
            if name == "vllm":
                return MagicMock()
            return original_find_spec(name)

        with (
            patch("importlib.util.find_spec", side_effect=mock_find_spec),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.version, "hip", new="5.7.0"),
            patch.object(shutil, "which", return_value=None),
            # ROCm runs on Linux; keep the macOS CPU-fallback check out of this test
            # when the suite itself runs on a Mac.
            patch.object(vllm_module, "sys", SimpleNamespace(platform="linux")),
        ):
            try:
                VLLMModel(
                    model_config=model_config,
                    dataset_config=dataset_config,
                    benchmark_config=benchmark_config,
                    log_metadata=False,
                )
            except NeedsSystemDependency:
                pytest.fail(
                    "NeedsSystemDependency was raised unexpectedly on ROCm hardware "
                    "without nvcc"
                )
            except Exception:
                pass  # Other exceptions are acceptable in this test


class TestOlmo3RopeParameters:
    """Tests for the OLMo-3 rope_parameters override fix."""

    def test_non_olmo3_model_no_rope_parameters_override(
        self, model_config: ModelConfig, benchmark_config: BenchmarkConfig
    ) -> None:
        """Test that non-OLMo-3 models don't get rope_parameters override.

        Args:
            model_config:
                Model configuration exercised by the test.
            benchmark_config:
                Benchmark configuration exercised by the test.
        """
        mock_llm_instance = MagicMock()
        mock_hf_model_config = MagicMock(spec=["dtype", "architectures", "model_type"])
        mock_hf_model_config.dtype = torch.float16
        mock_hf_model_config.model_type = "llama"
        mock_hf_model_config.architectures = ["LlamaForCausalLM"]
        mock_tokeniser = MagicMock()

        mock_vllm_module = MagicMock()
        mock_vllm_module.config = MagicMock(spec=[])

        with (
            patch(
                "euroeval.benchmark_modules.vllm.LLM",
                return_value=mock_llm_instance,
                create=True,
            ) as mock_llm_cls,
            patch(
                "euroeval.benchmark_modules.vllm.vllm",
                new=mock_vllm_module,
                create=True,
            ),
            patch("euroeval.benchmark_modules.vllm.clear_vllm"),
            patch(
                "euroeval.benchmark_modules.vllm.select_backend_and_parallelism",
                return_value=("mp", 1, 1),
            ),
            patch(
                "euroeval.benchmark_modules.vllm.internet_connection_available",
                return_value=True,
            ),
            patch(
                "euroeval.benchmark_modules.vllm.get_vllm_tokenisation_params",
                return_value={},
            ),
        ):
            load_model(
                model_config=model_config,
                benchmark_config=benchmark_config,
                attention_backend=None,
                generative_type=GenerativeType.INSTRUCTION_TUNED,
                true_max_model_len=4096,
                tokeniser=mock_tokeniser,
                hf_model_config=mock_hf_model_config,
            )

        call_kwargs = mock_llm_cls.call_args.kwargs
        # hf_overrides should be empty or not contain rope_parameters
        hf_overrides = call_kwargs.get("hf_overrides", {})
        assert "rope_parameters" not in hf_overrides

    def test_olmo3_model_by_architecture_only(
        self, model_config: ModelConfig, benchmark_config: BenchmarkConfig
    ) -> None:
        """Test OLMo-3 detection by architecture name alone.

        Args:
            model_config:
                Model configuration exercised by the test.
            benchmark_config:
                Benchmark configuration exercised by the test.
        """
        mock_llm_instance = MagicMock()
        mock_hf_model_config = MagicMock(
            spec=["dtype", "architectures", "model_type", "rope_theta", "rope_scaling"]
        )
        mock_hf_model_config.dtype = torch.bfloat16
        mock_hf_model_config.model_type = "olmo3"
        mock_hf_model_config.architectures = ["Olmo3ForCausalLM"]
        mock_hf_model_config.rope_theta = 10000
        mock_hf_model_config.rope_scaling = None
        mock_tokeniser = MagicMock()

        mock_vllm_module = MagicMock()
        mock_vllm_module.config = MagicMock(spec=[])

        with (
            patch(
                "euroeval.benchmark_modules.vllm.LLM",
                return_value=mock_llm_instance,
                create=True,
            ) as mock_llm_cls,
            patch(
                "euroeval.benchmark_modules.vllm.vllm",
                new=mock_vllm_module,
                create=True,
            ),
            patch("euroeval.benchmark_modules.vllm.clear_vllm"),
            patch(
                "euroeval.benchmark_modules.vllm.select_backend_and_parallelism",
                return_value=("mp", 1, 1),
            ),
            patch(
                "euroeval.benchmark_modules.vllm.internet_connection_available",
                return_value=True,
            ),
            patch(
                "euroeval.benchmark_modules.vllm.get_vllm_tokenisation_params",
                return_value={},
            ),
        ):
            load_model(
                model_config=model_config,
                benchmark_config=benchmark_config,
                attention_backend=None,
                generative_type=GenerativeType.INSTRUCTION_TUNED,
                true_max_model_len=8192,
                tokeniser=mock_tokeniser,
                hf_model_config=mock_hf_model_config,
            )

        call_kwargs = mock_llm_cls.call_args.kwargs
        rope_params = call_kwargs["hf_overrides"]["rope_parameters"]
        assert rope_params["rope_theta"] == 10000
        assert rope_params["rope_type"] == "default"

    def test_olmo3_model_gets_rope_parameters_override(
        self, model_config: ModelConfig, benchmark_config: BenchmarkConfig
    ) -> None:
        """Test that OLMo-3 models receive a rope_parameters override.

        OLMo-3 models have rope_theta and rope_scaling at the top level of
        config.json, but vLLM's olmo2.py implementation expects them nested in
        rope_parameters. This test verifies the fix in load_model() constructs
        the correct override.

        Args:
            model_config:
                Model configuration exercised by the test.
            benchmark_config:
                Benchmark configuration exercised by the test.
        """
        mock_llm_instance = MagicMock()
        mock_hf_model_config = MagicMock(
            spec=["dtype", "architectures", "model_type", "rope_theta", "rope_scaling"]
        )
        mock_hf_model_config.dtype = torch.bfloat16
        mock_hf_model_config.model_type = "olmo3"
        mock_hf_model_config.architectures = ["Olmo3ForCausalLM"]
        mock_hf_model_config.rope_theta = 500000
        mock_hf_model_config.rope_scaling = {
            "rope_type": "yarn",
            "factor": 8.0,
            "original_max_position_embeddings": 8192,
            "attention_factor": 1.2079441541679836,
            "beta_fast": 32.0,
            "beta_slow": 1.0,
        }
        mock_tokeniser = MagicMock()

        mock_vllm_module = MagicMock()
        mock_vllm_module.config = MagicMock(spec=[])

        with (
            patch(
                "euroeval.benchmark_modules.vllm.LLM",
                return_value=mock_llm_instance,
                create=True,
            ) as mock_llm_cls,
            patch(
                "euroeval.benchmark_modules.vllm.vllm",
                new=mock_vllm_module,
                create=True,
            ),
            patch("euroeval.benchmark_modules.vllm.clear_vllm"),
            patch(
                "euroeval.benchmark_modules.vllm.select_backend_and_parallelism",
                return_value=("mp", 1, 1),
            ),
            patch(
                "euroeval.benchmark_modules.vllm.internet_connection_available",
                return_value=True,
            ),
            patch(
                "euroeval.benchmark_modules.vllm.get_vllm_tokenisation_params",
                return_value={},
            ),
        ):
            load_model(
                model_config=model_config,
                benchmark_config=benchmark_config,
                attention_backend=None,
                generative_type=GenerativeType.INSTRUCTION_TUNED,
                true_max_model_len=65536,
                tokeniser=mock_tokeniser,
                hf_model_config=mock_hf_model_config,
            )

        mock_llm_cls.assert_called_once()
        call_kwargs = mock_llm_cls.call_args.kwargs
        assert "hf_overrides" in call_kwargs
        assert "rope_parameters" in call_kwargs["hf_overrides"]
        rope_params = call_kwargs["hf_overrides"]["rope_parameters"]
        assert rope_params["rope_theta"] == 500000
        assert rope_params["rope_type"] == "yarn"
        assert rope_params["factor"] == 8.0
        assert rope_params["original_max_position_embeddings"] == 8192
        assert rope_params["attention_factor"] == 1.2079441541679836
        assert rope_params["beta_fast"] == 32.0
        assert rope_params["beta_slow"] == 1.0

    def test_olmo3_with_existing_rope_parameters_not_overridden(
        self, model_config: ModelConfig, benchmark_config: BenchmarkConfig
    ) -> None:
        """Test that OLMo-3 models with existing rope_parameters are not overridden.

        Args:
            model_config:
                Model configuration exercised by the test.
            benchmark_config:
                Benchmark configuration exercised by the test.
        """
        mock_llm_instance = MagicMock()
        mock_hf_model_config = MagicMock(
            spec=["dtype", "architectures", "model_type", "rope_parameters"]
        )
        mock_hf_model_config.dtype = torch.bfloat16
        mock_hf_model_config.model_type = "olmo3"
        mock_hf_model_config.architectures = ["Olmo3ForCausalLM"]
        mock_hf_model_config.rope_parameters = {
            "rope_theta": 999999,
            "rope_type": "custom",
        }
        mock_tokeniser = MagicMock()

        mock_vllm_module = MagicMock()
        mock_vllm_module.config = MagicMock(spec=[])

        with (
            patch(
                "euroeval.benchmark_modules.vllm.LLM",
                return_value=mock_llm_instance,
                create=True,
            ) as mock_llm_cls,
            patch(
                "euroeval.benchmark_modules.vllm.vllm",
                new=mock_vllm_module,
                create=True,
            ),
            patch("euroeval.benchmark_modules.vllm.clear_vllm"),
            patch(
                "euroeval.benchmark_modules.vllm.select_backend_and_parallelism",
                return_value=("mp", 1, 1),
            ),
            patch(
                "euroeval.benchmark_modules.vllm.internet_connection_available",
                return_value=True,
            ),
            patch(
                "euroeval.benchmark_modules.vllm.get_vllm_tokenisation_params",
                return_value={},
            ),
        ):
            load_model(
                model_config=model_config,
                benchmark_config=benchmark_config,
                attention_backend=None,
                generative_type=GenerativeType.INSTRUCTION_TUNED,
                true_max_model_len=8192,
                tokeniser=mock_tokeniser,
                hf_model_config=mock_hf_model_config,
            )

        call_kwargs = mock_llm_cls.call_args.kwargs
        hf_overrides = call_kwargs.get("hf_overrides", {})
        # Should not override if rope_parameters already exists
        assert "rope_parameters" not in hf_overrides

    def test_olmo3_with_nested_rope_parameters_flattened(
        self, model_config: ModelConfig, benchmark_config: BenchmarkConfig
    ) -> None:
        """Test that nested rope_parameters (Transformers 5.x format) are flattened.

        Transformers 5.x uses nested rope_parameters with full_attention and
        sliding_attention sub-dicts. vLLM expects a flat structure, so we extract
        from full_attention and merge with top-level rope_theta.

        Args:
            model_config:
                Model configuration exercised by the test.
            benchmark_config:
                Benchmark configuration exercised by the test.
        """
        mock_llm_instance = MagicMock()
        mock_hf_model_config = MagicMock(
            spec=[
                "dtype",
                "architectures",
                "model_type",
                "rope_theta",
                "rope_parameters",
            ]
        )
        mock_hf_model_config.dtype = torch.bfloat16
        mock_hf_model_config.model_type = "olmo3"
        mock_hf_model_config.architectures = ["Olmo3ForCausalLM"]
        mock_hf_model_config.rope_theta = 250000
        mock_hf_model_config.rope_parameters = {
            "full_attention": {
                "rope_type": "yarn",
                "factor": 4.0,
                "original_max_position_embeddings": 16384,
                "attention_factor": 1.1,
                "beta_fast": 16.0,
                "beta_slow": 0.5,
            },
            "sliding_attention": {"rope_type": "yarn", "factor": 2.0},
        }
        mock_tokeniser = MagicMock()

        mock_vllm_module = MagicMock()
        mock_vllm_module.config = MagicMock(spec=[])

        with (
            patch(
                "euroeval.benchmark_modules.vllm.LLM",
                return_value=mock_llm_instance,
                create=True,
            ) as mock_llm_cls,
            patch(
                "euroeval.benchmark_modules.vllm.vllm",
                new=mock_vllm_module,
                create=True,
            ),
            patch("euroeval.benchmark_modules.vllm.clear_vllm"),
            patch(
                "euroeval.benchmark_modules.vllm.select_backend_and_parallelism",
                return_value=("mp", 1, 1),
            ),
            patch(
                "euroeval.benchmark_modules.vllm.internet_connection_available",
                return_value=True,
            ),
            patch(
                "euroeval.benchmark_modules.vllm.get_vllm_tokenisation_params",
                return_value={},
            ),
        ):
            load_model(
                model_config=model_config,
                benchmark_config=benchmark_config,
                attention_backend=None,
                generative_type=GenerativeType.INSTRUCTION_TUNED,
                true_max_model_len=32768,
                tokeniser=mock_tokeniser,
                hf_model_config=mock_hf_model_config,
            )

        mock_llm_cls.assert_called_once()
        call_kwargs = mock_llm_cls.call_args.kwargs
        assert "hf_overrides" in call_kwargs
        assert "rope_parameters" in call_kwargs["hf_overrides"]
        rope_params = call_kwargs["hf_overrides"]["rope_parameters"]
        # Should include top-level rope_theta
        assert rope_params["rope_theta"] == 250000
        # Should flatten from full_attention
        assert rope_params["rope_type"] == "yarn"
        assert rope_params["factor"] == 4.0
        assert rope_params["original_max_position_embeddings"] == 16384
        assert rope_params["attention_factor"] == 1.1
        assert rope_params["beta_fast"] == 16.0
        assert rope_params["beta_slow"] == 0.5
        # Should NOT include sliding_attention keys (they would conflict)
        # full_attention values take precedence


class TestSafeBatchDecode:
    """Tests for the `_safe_batch_decode` helper function."""

    def test_batch_decode_success(self) -> None:
        """Test that batch_decode is used when available."""
        mock_tokeniser = MagicMock()
        mock_tokeniser.batch_decode.return_value = ["hello", "world"]

        sequences = [[1, 2, 3], [4, 5, 6]]
        result = _safe_batch_decode(mock_tokeniser, sequences, skip_special_tokens=True)

        assert result == ["hello", "world"]
        mock_tokeniser.batch_decode.assert_called_once_with(
            sequences, skip_special_tokens=True
        )

    def test_fallback_to_individual_decode(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Test that decode falls back when batch_decode raises AttributeError.

        Args:
            caplog:
                Fixture for capturing log records during the test.
        """
        mock_tokeniser = MagicMock()
        mock_tokeniser.batch_decode.side_effect = AttributeError(
            "list object has no attribute replace"
        )
        mock_tokeniser.decode.side_effect = lambda seq, skip_special_tokens: (
            f"decoded_{seq}"
        )

        sequences = [[1, 2, 3], [4, 5, 6]]
        result = _safe_batch_decode(
            mock_tokeniser, sequences, skip_special_tokens=False
        )

        assert result == ["decoded_[1, 2, 3]", "decoded_[4, 5, 6]"]
        mock_tokeniser.decode.assert_any_call([1, 2, 3], skip_special_tokens=False)
        mock_tokeniser.decode.assert_any_call([4, 5, 6], skip_special_tokens=False)


class TestSkipImageProcessorContext:
    """Tests for _skip_image_processor_context.

    Regression for: models such as IMISLab/Maistros-8B-Instruct-4bit that carry a
    multimodal architecture (Mistral3ForConditionalGeneration) but are released without
    a preprocessor_config.json.  vLLM calls AutoImageProcessor.from_pretrained() for
    such models, which previously raised an unhandled OSError and prevented loading.
    """

    def test_suppresses_missing_image_processor_error(self) -> None:
        """Inside the context, from_pretrained returns None instead of raising."""

        def _raise_missing(
            cls: type,
            pretrained_model_name_or_path: str,
            *args: object,
            **kwargs: object,
        ) -> object:
            """Raise missing for this test.

            Args:
                cls:
                    Image processor class used by the mock.
                pretrained_model_name_or_path:
                    Pretrained model name or path supplied to the test.
                args:
                    Args supplied to the test.
                kwargs:
                    Kwargs supplied to the test.

            Raises:
                OSError:
                    If the simulated operation fails.
            """
            raise OSError(
                f"Can't load image processor for '{pretrained_model_name_or_path}'. "
                "If you were trying to load it from 'https://huggingface.co/models', "
                "make sure you don't have a local directory with the same name. "
                "Otherwise, make sure the path contains a preprocessor_config.json"
                " file."
            )

        real_func = AutoImageProcessor.from_pretrained.__func__
        AutoImageProcessor.from_pretrained = classmethod(_raise_missing)  # ty: ignore[invalid-assignment]
        try:
            with pytest.raises(OSError, match="Can't load image processor"):
                AutoImageProcessor.from_pretrained("missing-model")

            with _skip_image_processor_context():
                result = AutoImageProcessor.from_pretrained("missing-model")
            assert result is None

            # context exited: original behaviour restored
            with pytest.raises(OSError, match="Can't load image processor"):
                AutoImageProcessor.from_pretrained("missing-model")
        finally:
            AutoImageProcessor.from_pretrained = classmethod(real_func)  # ty: ignore[invalid-assignment]

    def test_unrelated_oserrors_are_not_suppressed(self) -> None:
        """OSErrors unrelated to image processor loading propagate unchanged."""

        def _raise_other(
            cls: type,
            pretrained_model_name_or_path: str,
            *args: object,
            **kwargs: object,
        ) -> object:
            """Raise other for this test.

            Args:
                cls:
                    Image processor class used by the mock.
                pretrained_model_name_or_path:
                    Pretrained model name or path supplied to the test.
                args:
                    Args supplied to the test.
                kwargs:
                    Kwargs supplied to the test.

            Raises:
                OSError:
                    If the simulated operation fails.
            """
            raise OSError("Some other file-system error")

        real_func = AutoImageProcessor.from_pretrained.__func__
        AutoImageProcessor.from_pretrained = classmethod(_raise_other)  # ty: ignore[invalid-assignment]
        try:
            with _skip_image_processor_context():
                with pytest.raises(OSError, match="Some other file-system error"):
                    AutoImageProcessor.from_pretrained("any-model")
        finally:
            AutoImageProcessor.from_pretrained = classmethod(real_func)  # ty: ignore[invalid-assignment]


class TestVLLMClassification:
    """Tests for vLLM classification schemas, prompts, and logprobs."""

    def test_base_few_shot_prompt_uses_json_answer(
        self, dataset_config: DatasetConfig
    ) -> None:
        """Base few-shot examples include the same JSON answer contract.

        Args:
            dataset_config:
                Dataset configuration exercised by the test.
        """
        config = self._classification_config(
            dataset_config=dataset_config,
            label_mapping={"positive": "agree", "negative": "disagree"},
        )
        examples = {"text": ["new text"]}
        prepared = apply_prompt(
            examples=examples,
            few_shot_examples=[{"text": "old text", "label": "positive"}],
            model_config=MagicMock(),
            dataset_config=config,
            generative_type=GenerativeType.BASE,
            always_populate_text_field=True,
            tokeniser=None,
            classification_output_key="label",
        )

        assert json.dumps({"label": "agree"}) in prepared["text"][0]
        assert prepared["text"][0].count('Label: {"label": "agree"}') == 1

    @staticmethod
    def _classification_config(
        dataset_config: DatasetConfig,
        task_group: TaskGroup = TaskGroup.SEQUENCE_CLASSIFICATION,
        labels: list[str] | None = None,
        label_mapping: dict[str, str] | None = None,
    ) -> DatasetConfig:
        """Return a small classification configuration for prompt tests.

        Args:
            dataset_config:
                Dataset configuration exercised by the test.
            task_group (optional):
                Task group used to configure the test dataset. Defaults to
                ``TaskGroup.SEQUENCE_CLASSIFICATION``.
            labels (optional):
                Candidate labels for the test dataset. Defaults to None, which uses
                positive and negative labels.
            label_mapping (optional):
                Mapping from dataset labels to prompt labels. Defaults to None, which
                maps each label to itself.

        Returns:
            A copied dataset configuration for classification prompt tests.
        """
        config = copy.copy(dataset_config)
        labels = ["positive", "negative"] if labels is None else labels
        config.task = dataclasses.replace(
            dataset_config.task, task_group=task_group, default_labels=labels
        )
        config.labels = labels
        config.prompt_label_mapping = (
            {label: label for label in labels}
            if label_mapping is None
            else label_mapping
        )
        config.prompt_prefix = "Choose one of {labels_str}."
        config.prompt_template = "Text: {text}\nLabel: {label}"
        config.instruction_prompt = "Classify {text} as one of {labels_str}."
        return config

    def test_dynamic_classification_uses_open_json_schema(
        self, dataset_config: DatasetConfig
    ) -> None:
        """Variable-choice classifications require a JSON object without enum.

        Args:
            dataset_config:
                Dataset configuration exercised by the test.
        """
        config = self._classification_config(
            dataset_config=dataset_config,
            task_group=TaskGroup.MULTIPLE_CHOICE_CLASSIFICATION,
            labels=[],
            label_mapping={},
        )
        model = self._model(config=config, generative_type=GenerativeType.BASE)
        with patch(
            "euroeval.benchmark_modules.vllm.StructuredOutputsParams",
            side_effect=lambda **kwargs: SimpleNamespace(**kwargs),
            create=True,
        ):
            structured = model._setup_structured_outputs(inputs={"text": ["prompt"]})

        assert structured is not None
        schema = structured.json
        assert isinstance(schema, dict)
        assert schema["properties"]["label"] == {"type": "string"}
        assert "enum" not in schema["properties"]["label"]

    @staticmethod
    def _model(config: DatasetConfig, generative_type: GenerativeType) -> VLLMModel:
        """Return an uninitialised vLLM model for configuration-only tests.

        Args:
            config:
                Config supplied to the test.
            generative_type:
                Generative type used by the test model.

        Returns:
            An uninitialised vLLM model populated with test configuration.
        """
        model = object.__new__(VLLMModel)
        model.dataset_config = config
        model.benchmark_config = MagicMock(generative_type=generative_type)
        model.model_config = MagicMock(model_id="test-model", param=None)
        model.log_metadata = False
        return model

    def test_dynamic_mcq_choices_are_json_objects(
        self, dataset_config: DatasetConfig
    ) -> None:
        """Variable-length MCQ choices are included in the JSON prompt contract.

        Args:
            dataset_config:
                Dataset configuration exercised by the test.
        """
        config = self._classification_config(
            dataset_config=dataset_config,
            task_group=TaskGroup.MULTIPLE_CHOICE_CLASSIFICATION,
            labels=[],
            label_mapping={},
        )
        config.prompt_template = "{text}\nChoose {labels_str}. Answer: {label}"
        prepared = apply_prompt(
            examples={"text": ["Question?\na. first\nb. second"]},
            few_shot_examples=[],
            model_config=MagicMock(),
            dataset_config=config,
            generative_type=GenerativeType.BASE,
            always_populate_text_field=True,
            tokeniser=None,
            classification_output_key="label",
        )

        assert '{"label": "a"}' in prepared["text"][0]
        assert '{"label": "b"}' in prepared["text"][0]

    def test_json_choices_leave_quoted_label_in_input_unchanged(
        self, dataset_config: DatasetConfig
    ) -> None:
        """Structured choices do not rewrite matching text in the user input.

        Args:
            dataset_config:
                Dataset configuration exercised by the test.
        """
        config = self._classification_config(
            dataset_config=dataset_config,
            label_mapping={"positive": "agree", "negative": "disagree"},
        )
        prepared = apply_prompt(
            examples={"text": ["The user wrote 'positive' in this message."]},
            few_shot_examples=[],
            model_config=MagicMock(),
            dataset_config=config,
            generative_type=GenerativeType.BASE,
            always_populate_text_field=True,
            tokeniser=None,
            classification_output_key="label",
        )

        assert "The user wrote 'positive' in this message." in prepared["text"][0]
        assert '{"label": "agree"}' in prepared["text"][0]
        assert '{"label": "positive"}' not in prepared["text"][0]

    def test_logprob_trimming_matches_the_complete_label(self) -> None:
        """Overlapping and mapped labels start scoring at the actual JSON value."""
        scores = [
            [('"', -0.1)],
            [("New", -0.2), ("York", -0.3)],
            [(" York", -0.4)],
            [('"', -0.5)],
        ]
        assert find_label_logprob_start(logprobs_list=scores, value="New York") == 1
        unicode_scores = [[('"', -0.1)], [("▁Å", -0.2)], [("land", -0.3)]]
        assert (
            find_label_logprob_start(logprobs_list=unicode_scores, value="Åland") == 1
        )

    def test_non_classification_bypasses_structured_schema(
        self, dataset_config: DatasetConfig
    ) -> None:
        """Unlabelled text generation does not receive a classification schema.

        Args:
            dataset_config:
                Dataset configuration exercised by the test.
        """
        config = self._classification_config(
            dataset_config=dataset_config,
            task_group=TaskGroup.TEXT_TO_TEXT,
            labels=[],
            label_mapping={},
        )
        model = self._model(config=config, generative_type=GenerativeType.BASE)
        assert model._setup_structured_outputs(inputs={"text": ["prompt"]}) is None

    def test_parse_json_completion(self) -> None:
        """VLLM completion parsing preserves the JSON response for extraction."""
        model = object.__new__(VLLMModel)
        model._tokeniser = MagicMock()
        model._tokeniser.batch_decode.side_effect = [
            ['{"label": "café"}'],
            ['{"label": "café"}'],
        ]
        model._tokeniser.return_value = SimpleNamespace(input_ids=[[1]])
        model._remove_reasoning_content = MagicMock(
            side_effect=lambda completions: completions
        )
        model._remove_stop_tokens = MagicMock(
            side_effect=lambda completions: completions
        )
        raw_output = SimpleNamespace(outputs=[SimpleNamespace(token_ids=[1])])
        sampling_params = MagicMock(prompt_logprobs=None)

        completions, _ = model._parse_completions(
            raw_outputs=[raw_output], sampling_params=sampling_params
        )

        assert completions == ['{"label": "café"}']

    @pytest.mark.parametrize(
        ("generative_type", "inputs"),
        [
            (GenerativeType.REASONING, {"text": ["prompt"]}),
            (GenerativeType.BASE, {"bpc_prompt": ["prompt"]}),
        ],
    )
    def test_structured_schema_bypass(
        self,
        dataset_config: DatasetConfig,
        generative_type: GenerativeType,
        inputs: dict[str, list[str]],
    ) -> None:
        """Reasoning and BPC generation bypass structured decoding.

        Args:
            dataset_config:
                Dataset configuration exercised by the test.
            generative_type:
                Generative type supplied to the test.
            inputs:
                Inputs supplied to the test.
        """
        config = self._classification_config(dataset_config=dataset_config)
        model = self._model(config=config, generative_type=generative_type)
        assert model._setup_structured_outputs(inputs=inputs) is None

    def test_structured_schema_uses_mapped_labels(
        self, dataset_config: DatasetConfig
    ) -> None:
        """Classification schemas enumerate mapped Unicode-safe scalar labels.

        Args:
            dataset_config:
                Dataset configuration exercised by the test.
        """
        config = self._classification_config(
            dataset_config=dataset_config,
            labels=["positive", "negative"],
            label_mapping={"positive": "café", "negative": "нет"},
        )
        model = self._model(config=config, generative_type=GenerativeType.BASE)
        with patch(
            "euroeval.benchmark_modules.vllm.StructuredOutputsParams",
            side_effect=lambda **kwargs: SimpleNamespace(**kwargs),
            create=True,
        ):
            structured = model._setup_structured_outputs(inputs={"text": ["prompt"]})

        assert structured is not None
        schema = structured.json
        assert isinstance(schema, dict)
        assert schema["properties"]["label"]["enum"] == ["café", "нет"]

    def test_variable_choice_backend_passes_json_contract(
        self, dataset_config: DatasetConfig
    ) -> None:
        """The vLLM backend passes the JSON key to dataset preparation.

        Args:
            dataset_config:
                Dataset configuration exercised by the test.
        """
        config = self._classification_config(
            dataset_config=dataset_config,
            task_group=TaskGroup.MULTIPLE_CHOICE_CLASSIFICATION,
            labels=[],
            label_mapping={},
        )
        model = self._model(config=config, generative_type=GenerativeType.BASE)
        model._tokeniser = MagicMock()
        with patch(
            "euroeval.benchmark_modules.vllm._prepare_dataset_helper",
            return_value=MagicMock(),
        ) as prepare:
            model.prepare_dataset(dataset=MagicMock(), task=config.task, itr_idx=0)

        assert prepare.call_args.kwargs["classification_output_key"] == "label"


class TestVLLMPromptTruncation:
    """Tests for the BOS-token guard in VLLMModel's instruction-tuned truncation path.

    Regression tests for the bug where `prompt.replace(bos_token, "")` raised a
    `TypeError` when `bos_token` is ``None`` (e.g., Qwen/Qwen3.5-2B).
    """

    @pytest.mark.parametrize(
        argnames=["bos_token"],
        argvalues=[(None,), ("<s>",)],
        ids=["bos_token_none", "bos_token_string"],
    )
    def test_generate_instruction_tuned_truncation_without_bos_token_error(
        self, bos_token: str | None
    ) -> None:
        """Test that the instruction-tuned truncation path handles bos_token=None.

        Regression test: when bos_token is None and generate() calls
        prompt.replace(bos_token, ""), a TypeError was raised. The fix guards
        the replace() call with an explicit None check.

        Args:
            bos_token:
                Bos token supplied to the test.
        """
        end_of_chat_token = "<|im_end|>"
        bos_prefix = bos_token or ""
        prompt = (
            f"{bos_prefix}system{end_of_chat_token}"
            f"few_shot_q{end_of_chat_token}"
            f"few_shot_a{end_of_chat_token}"
            f"query"
        )
        max_model_length = 20
        max_generated_tokens = 5
        max_tokens_per_prompt = max_model_length - max_generated_tokens

        # The tokenizer is called multiple times during generate():
        #   1st call  – initial length check (prompt is too long → triggers truncation)
        #   2nd call  – length check after removing one few-shot pair (now fits)
        #   3rd call  – special-token removal on the final completions
        tokenize_call_count = [0]

        def _mock_tokenize(*args, **kwargs) -> MagicMock:
            """Mock tokenize for this test.

            Args:
                args:
                    Args supplied to the test.
                kwargs:
                    Kwargs supplied to the test.

            Returns:
                The value returned by the test helper.
            """
            result = MagicMock()
            tokenize_call_count[0] += 1
            if tokenize_call_count[0] == 1:
                result.input_ids = [list(range(max_tokens_per_prompt))]
            else:
                result.input_ids = [list(range(3))]
            return result

        mock_inner_output = MagicMock()
        mock_inner_output.token_ids = [1, 2, 3]
        mock_vllm_output = MagicMock()
        mock_vllm_output.outputs = [mock_inner_output]

        tokeniser = MagicMock()
        tokeniser.bos_token = bos_token
        tokeniser.pad_token_id = 1
        tokeniser.pad_token = "<pad>"
        tokeniser.eos_token_id = 2
        tokeniser.eos_token = "</s>"
        tokeniser.model_max_length = max_model_length
        tokeniser.decode.return_value = end_of_chat_token
        tokeniser.batch_decode.return_value = ["generated text"]
        tokeniser.side_effect = _mock_tokenize

        model = object.__new__(VLLMModel)
        model._tokeniser = tokeniser
        model.benchmark_config = MagicMock()
        model.benchmark_config.generative_type = GenerativeType.INSTRUCTION_TUNED
        model.end_of_chat_token_ids = (100,)
        model.end_of_reasoning_token = None
        model.custom_stop_tokens = []
        model.log_metadata = False
        model.buffer = {}
        model.model_config = MagicMock()
        model.model_config.model_id = "test-model"
        model.model_config.generation_config = None
        model.dataset_config = MagicMock()
        model.dataset_config.max_generated_tokens = max_generated_tokens
        model.dataset_config.num_few_shot_examples = 1
        model.dataset_config.prompt_label_mapping = {}
        model.dataset_config.labels = []
        model.dataset_config.task.uses_structured_output = False
        model.dataset_config.task.uses_logprobs = False
        model.dataset_config.task.requires_logprobs = False
        model._model = MagicMock()
        model._model.generate.return_value = [mock_vllm_output]

        def _make_sampling_params(**kwargs) -> MagicMock:
            # Mirror the constructor kwargs onto the mock so the code under test reads
            # back the real values (e.g. `prompt_logprobs=None` selects the generation
            # path rather than the BPC scoring path).
            """Build sampling parameters that expose constructor values to the test.

            Mirroring the arguments lets ``generate`` distinguish normal generation
            from BPC scoring based on the configured ``prompt_logprobs`` value.

            Args:
                kwargs:
                    Sampling parameter values passed by the code under test.

            Returns:
                A mock with each sampling parameter available as an attribute.
            """
            sampling_params = MagicMock()
            for key, value in kwargs.items():
                setattr(sampling_params, key, value)
            return sampling_params

        with (
            patch(
                "euroeval.benchmark_modules.vllm.SamplingParams",
                create=True,
                side_effect=_make_sampling_params,
            ),
            patch(
                "euroeval.benchmark_modules.vllm.get_first_label_token_mapping",
                return_value={},
            ),
        ):
            result = model.generate(inputs={"text": [prompt]})

        assert len(result.sequences) == 1
        assert result.sequences[0] == "generated text"


class _ReachedNextStep(Exception):
    """Raised by a patched initialisation step that follows the macOS check."""
