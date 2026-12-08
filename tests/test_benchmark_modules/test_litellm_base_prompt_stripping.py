"""Tests that LiteLLMModel strips trailing whitespace on base prompts."""

import dataclasses
from unittest.mock import patch

from litellm.types.utils import (
    Choices,
    ModelResponse,
    TextChoices,
    TextCompletionResponse,
)

from euroeval.benchmark_modules.litellm import LiteLLMModel
from euroeval.data_models import BenchmarkConfig, DatasetConfig, ModelConfig
from euroeval.enums import GenerativeType


class TestBasePromptTrailingWhitespaceStripping:
    """Tests that LiteLLMModel strips trailing whitespace on base prompts."""

    def test_base_prompt_trailing_space_is_stripped_without_mutating_inputs(
        self,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        benchmark_config: BenchmarkConfig,
    ) -> None:
        """Base completion prompts lose dangling trailing spaces before API calls.

        Args:
            model_config:
                Model configuration fixture.
            dataset_config:
                Dataset configuration fixture.
            benchmark_config:
                Benchmark configuration fixture.
        """
        base_config = dataclasses.replace(
            benchmark_config, generative_type=GenerativeType.BASE
        )
        model = object.__new__(LiteLLMModel)
        model.model_config = model_config
        model.dataset_config = dataset_config
        model.benchmark_config = base_config
        model.generation_kwargs = {"max_tokens": 16}
        model.log_metadata = False
        model.buffer = {"max_concurrent_calls": 4}
        model._parameter_adjustments = set()
        model._max_thinking_budget = None

        seen_inputs: list[str] = []

        async def fake_generate_async(
            model_id: str,
            inputs: list[str],
            max_concurrent_calls: int,
            **kwargs: object,
        ) -> tuple[list[tuple[int, TextCompletionResponse]], list[object]]:
            """Capture outgoing completion prompts and return synthetic responses.

            Args:
                model_id:
                    Model identifier passed by `LiteLLMModel.generate`.
                inputs:
                    Prompts sent to the completion API.
                max_concurrent_calls:
                    Concurrency limit passed by `LiteLLMModel.generate`.
                **kwargs:
                    Additional generation parameters.

            Returns:
                Tuple of synthetic response pairs and an empty failure list.
            """
            del max_concurrent_calls, kwargs
            seen_inputs.extend(inputs)
            return [
                (
                    idx,
                    TextCompletionResponse(
                        id=f"cmpl-{idx}",
                        choices=[
                            TextChoices(finish_reason="stop", index=0, text="Tórshavn")
                        ],
                        model=model_id,
                    ),
                )
                for idx in range(len(inputs))
            ], []

        original_prompts = ["Text: X\nQuestion: Y?\nAnswer: ", "   "]
        inputs = {"text": list(original_prompts)}

        with patch.object(model, "_generate_async", side_effect=fake_generate_async):
            output = model.generate(inputs)

        assert seen_inputs == ["Text: X\nQuestion: Y?\nAnswer:", "   "]
        # Original inputs list must remain unmodified so ModelCache keys align.
        assert inputs["text"] == original_prompts
        assert output.sequences == ["Tórshavn", "Tórshavn"]

    def test_chat_messages_are_not_stripped(
        self,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        benchmark_config: BenchmarkConfig,
    ) -> None:
        """Instruction-tuned chat messages pass through untouched.

        Args:
            model_config:
                Model configuration fixture.
            dataset_config:
                Dataset configuration fixture.
            benchmark_config:
                Benchmark configuration fixture.
        """
        chat_config = dataclasses.replace(
            benchmark_config, generative_type=GenerativeType.INSTRUCTION_TUNED
        )
        model = object.__new__(LiteLLMModel)
        model.model_config = model_config
        model.dataset_config = dataset_config
        model.benchmark_config = chat_config
        model.generation_kwargs = {"max_completion_tokens": 16}
        model.log_metadata = False
        model.buffer = {"max_concurrent_calls": 4}
        model._parameter_adjustments = set()
        model._max_thinking_budget = None

        seen_inputs: list[object] = []

        async def fake_generate_async(
            model_id: str,
            inputs: list[object],
            max_concurrent_calls: int,
            **kwargs: object,
        ) -> tuple[list[tuple[int, ModelResponse]], list[object]]:
            """Capture outgoing chat messages and return a synthetic response.

            Args:
                model_id:
                    Model identifier passed by `LiteLLMModel.generate`.
                inputs:
                    Chat message lists sent to the API.
                max_concurrent_calls:
                    Concurrency limit passed by `LiteLLMModel.generate`.
                **kwargs:
                    Additional generation parameters.

            Returns:
                Tuple of synthetic chat response pairs and an empty failure list.
            """
            del max_concurrent_calls, kwargs
            seen_inputs.extend(inputs)
            return [
                (
                    0,
                    ModelResponse(
                        id="chat-0",
                        choices=[
                            Choices(
                                finish_reason="stop",
                                index=0,
                                message={"role": "assistant", "content": "Tórshavn"},
                            )
                        ],
                        model=model_id,
                    ),
                )
            ], []

        messages = [[{"role": "user", "content": "Answer: "}]]
        with patch.object(model, "_generate_async", side_effect=fake_generate_async):
            output = model.generate({"messages": messages})

        assert seen_inputs == messages
        assert output.sequences == ["Tórshavn"]
