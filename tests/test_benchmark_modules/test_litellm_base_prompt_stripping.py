"""Tests that LiteLLMModel strips trailing whitespace on base prompts."""

import dataclasses
import logging
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from litellm.types.utils import (
    Choices,
    ModelResponse,
    TextChoices,
    TextCompletionResponse,
)

from euroeval.benchmark_modules.litellm import LiteLLMModel
from euroeval.caching_utils import cache_arguments
from euroeval.data_models import BenchmarkConfig, DatasetConfig, ModelConfig
from euroeval.enums import GenerativeType
from euroeval.exceptions import InvalidModel
from euroeval.logging_utils import log


class TestBasePromptTrailingWhitespaceStripping:
    """Tests that LiteLLMModel strips trailing whitespace on base prompts."""

    @pytest.mark.parametrize("strip_prompts", [True, False])
    @pytest.mark.parametrize("label_mapping", [{"a": "custom"}, {}])
    def test_base_prompt_trailing_space_is_stripped_without_mutating_inputs(
        self,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        benchmark_config: BenchmarkConfig,
        strip_prompts: bool,
        label_mapping: dict[str, str],
    ) -> None:
        """Base completion prompts lose dangling trailing spaces before API calls.

        Args:
            model_config:
                Model configuration fixture.
            dataset_config:
                Dataset configuration fixture.
            benchmark_config:
                Benchmark configuration fixture.
            strip_prompts:
                Whether spaces merge into the label token.
            label_mapping:
                Dataset labels, or an empty mapping to exercise fallback labels.
        """
        dataset_config = deepcopy(dataset_config)
        dataset_config.prompt_label_mapping = label_mapping
        base_config = dataclasses.replace(
            benchmark_config, generative_type=GenerativeType.BASE
        )
        base_config = dataclasses.replace(base_config, tokenizer="local-tokenizer")
        with (
            patch(
                "euroeval.benchmark_modules.litellm.set_up_benchmark_config_for_model"
            ),
            patch(
                "euroeval.benchmark_modules.litellm.load_tokeniser",
                return_value=lambda text, **kwargs: SimpleNamespace(
                    input_ids={
                        ": ": [1, 2],
                        **{
                            ": " + label: [1, 3] if strip_prompts else [1, 2, 3]
                            for label in (
                                list(label_mapping.values()) or ["negative", "positive"]
                            )
                        },
                    }[text]
                ),
            ),
            patch(
                "euroeval.benchmark_modules.litellm.get_first_label_token_mapping",
                return_value={},
            ),
        ):
            model = LiteLLMModel(
                model_config=model_config,
                dataset_config=dataset_config,
                benchmark_config=base_config,
                log_metadata=False,
                max_tokens=16,
            )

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

        original_prompts = ["  Text: X\nQuestion: Y?\nAnswer: ", "   ", ""]
        inputs = {"text": list(original_prompts)}

        with patch.object(model, "_generate_async", side_effect=fake_generate_async):
            output = model.generate(inputs)

        assert seen_inputs == (
            [prompt.strip() for prompt in original_prompts]
            if strip_prompts
            else original_prompts
        )
        assert inputs["text"] == original_prompts
        assert output.sequences == ["Tórshavn"] * len(original_prompts)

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
            benchmark_config,
            generative_type=GenerativeType.INSTRUCTION_TUNED,
            tokenizer="unavailable-chat-tokenizer",
        )
        with (
            patch(
                "euroeval.benchmark_modules.litellm.load_tokeniser",
                side_effect=AssertionError("Chat must not load a prompt tokenizer"),
            ),
            patch(
                "euroeval.benchmark_modules.litellm.set_up_benchmark_config_for_model"
            ),
            patch(
                "euroeval.benchmark_modules.litellm.get_first_label_token_mapping",
                return_value={},
            ),
        ):
            model = LiteLLMModel(
                model_config=model_config,
                dataset_config=dataset_config,
                benchmark_config=chat_config,
                log_metadata=False,
                max_completion_tokens=16,
            )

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


@pytest.mark.parametrize("selection", ["org/tokenizer", "/tmp/tokenizer"])
def test_explicit_tokenizer_loading_failure(
    selection: str,
    model_config: ModelConfig,
    dataset_config: DatasetConfig,
    benchmark_config: BenchmarkConfig,
) -> None:
    """Explicit selection failures abort construction using existing loading settings.

    Args:
        selection: Requested repository or local path.
        model_config: Model configuration fixture.
        dataset_config: Dataset configuration fixture.
        benchmark_config: Benchmark configuration fixture.
    """
    config = dataclasses.replace(
        benchmark_config,
        generative_type=GenerativeType.BASE,
        tokenizer=selection,
        trust_remote_code=False,
    )
    with (
        patch("euroeval.benchmark_modules.litellm.set_up_benchmark_config_for_model"),
        patch(
            "euroeval.benchmark_modules.litellm.load_tokeniser",
            side_effect=InvalidModel(f"Could not load tokeniser {selection!r}"),
        ) as loader,
        pytest.raises(InvalidModel, match=selection),
    ):
        LiteLLMModel(
            model_config=model_config,
            dataset_config=dataset_config,
            benchmark_config=config,
            log_metadata=False,
        )
    loader.assert_called_once_with(
        model=None,
        model_id=selection,
        trust_remote_code=False,
        model_config=model_config,
    )


def test_unknown_tokenizer_warns_at_startup_and_preserves_prompts(
    model_config: ModelConfig,
    dataset_config: DatasetConfig,
    benchmark_config: BenchmarkConfig,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Unknown tokenization warns once before any completion and preserves inputs.

    Args:
        model_config: Model configuration fixture.
        dataset_config: Dataset configuration fixture.
        benchmark_config: Benchmark configuration fixture.
        caplog: Captured startup diagnostics.
    """
    config = dataclasses.replace(
        benchmark_config, generative_type=GenerativeType.BASE, tokenizer=None
    )
    with (
        patch("euroeval.benchmark_modules.litellm.set_up_benchmark_config_for_model"),
        patch(
            "euroeval.benchmark_modules.litellm.get_first_label_token_mapping",
            return_value={},
        ),
        patch("euroeval.benchmark_modules.litellm.load_tokeniser") as loader,
        patch(
            "euroeval.benchmark_modules.litellm.log_once",
            new=cache_arguments("message")(log),
        ),
        caplog.at_level(logging.WARNING, logger="euroeval"),
    ):
        model = LiteLLMModel(
            model_config=model_config,
            dataset_config=dataset_config,
            benchmark_config=config,
            log_metadata=False,
        )
        warnings = [
            record for record in caplog.records if "--tokenizer" in record.message
        ]
        assert len(warnings) == 1
        assert "scores" in warnings[0].message
        prompts = ["  Answer: ", "   ", ""]
        response = TextCompletionResponse(
            choices=[TextChoices(finish_reason="stop", index=0, text="positive")],
            model=model_config.model_id,
        )
        with patch.object(
            model,
            "_generate_async",
            return_value=([(idx, response) for idx in range(len(prompts))], []),
        ) as generate:
            model.generate(inputs={"text": list(prompts)})
            model.generate(inputs={"text": list(prompts)})
        assert generate.call_args.kwargs["inputs"] == prompts
        assert len([r for r in caplog.records if "--tokenizer" in r.message]) == 1
        loader.assert_not_called()
