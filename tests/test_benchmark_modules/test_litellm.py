"""Unit tests for the `litellm` module."""

import asyncio
import copy
import dataclasses
import json
import re
import typing as t
from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import litellm
import pytest
from datasets import Dataset, DatasetDict
from litellm.exceptions import BadGatewayError, BadRequestError, UnsupportedParamsError
from litellm.llms.deepseek.chat.transformation import DeepSeekChatConfig
from litellm.types.utils import (
    Choices,
    ModelResponse,
    TextChoices,
    TextCompletionResponse,
)

from euroeval.benchmark_modules.litellm import (
    MODEL_MAX_LENGTH_MAPPING,
    MODEL_RELEASE_DATE_MAPPING,
    NUM_PARAMS_MAPPING,
    REASONING_MODELS,
    VOCAB_SIZE_MAPPING,
    LiteLLMModel,
    clean_model_id,
    get_api_model_release_date,
    set_up_benchmark_config_for_model,
)
from euroeval.constants import (
    CLASSIFICATION_OUTPUT_KEY,
    MAX_LITELLM_LOGPROBS,
    NUM_GENERATION_TOKENS_FOR_CLASSIFICATION,
    REASONING_MAX_TOKENS,
)
from euroeval.data_models import BenchmarkConfig, DatasetConfig, ModelConfig
from euroeval.enums import GenerativeType, ParameterAdjustment, TaskGroup
from euroeval.exceptions import InvalidBenchmark, InvalidModel, NeedsEnvironmentVariable
from euroeval.model_loading import load_model


class TestBPCGating:
    """Tests that BPC scoring is rejected for LiteLLM backend.

    BPC validation happens in load_model() before backend initialization.
    """

    def test_bpc_rejected_for_litellm(
        self,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        benchmark_config: BenchmarkConfig,
    ) -> None:
        """BPC scoring raises InvalidModel for LiteLLM backend.

        Args:
            model_config:
                The model configuration fixture.
            dataset_config:
                The dataset configuration fixture.
            benchmark_config:
                The benchmark configuration fixture.
        """
        bpc_config = dataclasses.replace(benchmark_config, use_bits_per_character=True)
        with pytest.raises(InvalidModel, match="vLLM backend"):
            load_model(
                model_config=model_config,
                dataset_config=dataset_config,
                benchmark_config=bpc_config,
            )


class TestClassificationStructuredOutput:
    """Tests for LiteLLM classification JSON prompts and schemas."""

    def test_classification_response_schema_uses_mapped_scalar_labels(
        self,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        benchmark_config: BenchmarkConfig,
    ) -> None:
        """The response schema uses mapped labels as a scalar enum.

        Args:
            model_config:
                The model configuration fixture.
            dataset_config:
                The dataset configuration fixture.
            benchmark_config:
                The benchmark configuration fixture.
        """
        labels = ["positive", "negative"]
        label_mapping = {"positive": "agree", "negative": "disagree"}
        config = _classification_dataset_config(
            dataset_config=dataset_config,
            task_group=TaskGroup.SEQUENCE_CLASSIFICATION,
            labels=labels,
            label_mapping=label_mapping,
            num_few_shot_examples=2,
        )
        model = LiteLLMModel(
            model_config=dataclasses.replace(model_config, model_id="openai/gpt-4o"),
            dataset_config=config,
            benchmark_config=dataclasses.replace(
                benchmark_config, generative_type=GenerativeType.INSTRUCTION_TUNED
            ),
            log_metadata=False,
        )
        with patch.object(
            model,
            "_probe_generation_kwargs",
            side_effect=lambda generation_kwargs, test_input: generation_kwargs,
        ):
            generation_kwargs = model.get_generation_kwargs(dataset_config=config)

        schema = generation_kwargs["response_format"].model_json_schema()
        label_schema = schema["properties"][CLASSIFICATION_OUTPUT_KEY]
        assert label_schema["type"] == "string"
        assert label_schema["enum"] == list(label_mapping.values())
        assert "items" not in label_schema
        assert config.max_generated_tokens == NUM_GENERATION_TOKENS_FOR_CLASSIFICATION

    @pytest.mark.parametrize(
        ("task_group", "labels", "label_mapping"),
        [
            (
                TaskGroup.SEQUENCE_CLASSIFICATION,
                ["positive", "negative"],
                {"positive": "agree", "negative": "disagree"},
            ),
            (
                TaskGroup.MULTIPLE_CHOICE_CLASSIFICATION,
                ["a", "b"],
                {"a": "option alpha", "b": "option beta"},
            ),
        ],
    )
    @pytest.mark.parametrize("few_shot", [False, True], ids=["zero-shot", "few-shot"])
    def test_prepared_messages_use_json_contract(
        self,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        benchmark_config: BenchmarkConfig,
        task_group: TaskGroup,
        labels: list[str],
        label_mapping: dict[str, str],
        few_shot: bool,
    ) -> None:
        """Prepared messages embed JSON choices in the localised sentence.

        Args:
            model_config:
                The model configuration fixture.
            dataset_config:
                The dataset configuration fixture.
            benchmark_config:
                The benchmark configuration fixture.
            task_group:
                The classification task group to configure.
            labels:
                The source labels used by the task.
            label_mapping:
                Mapping from source labels to prompted output labels.
            few_shot:
                Whether few-shot examples are enabled.
        """
        num_few_shot_examples = 2
        config = _classification_dataset_config(
            dataset_config=dataset_config,
            task_group=task_group,
            labels=labels,
            label_mapping=label_mapping,
            num_few_shot_examples=num_few_shot_examples,
        )
        model = _new_litellm_model(
            model_config=model_config,
            dataset_config=config,
            benchmark_config=dataclasses.replace(benchmark_config, few_shot=few_shot),
            generative_type=GenerativeType.INSTRUCTION_TUNED,
        )
        dataset = _classification_dataset(
            task_group=task_group,
            labels=labels,
            num_train_examples=num_few_shot_examples,
        )

        prepared = model.prepare_dataset(dataset=dataset, task=config.task, itr_idx=0)
        messages = prepared["test"]["messages"][0]
        user_messages = [message for message in messages if message["role"] == "user"]
        assistant_messages = [
            message for message in messages if message["role"] == "assistant"
        ]

        assert len(assistant_messages) == (num_few_shot_examples if few_shot else 0)
        final_prompt = user_messages[-1]["content"]
        assert "Classification text" in final_prompt or "Question" in final_prompt
        valid_outputs = [
            json.dumps({CLASSIFICATION_OUTPUT_KEY: label}, ensure_ascii=False)
            for label in label_mapping.values()
        ]
        assert all(output in final_prompt for output in valid_outputs)
        bare_labels = config.get_labels_str(
            labels=(
                labels
                if task_group == TaskGroup.MULTIPLE_CHOICE_CLASSIFICATION
                else list(label_mapping.values())
            )
        )
        assert all(bare_labels not in message["content"] for message in user_messages)
        assert config.main_language.or_separator in final_prompt
        assert final_prompt.startswith("Classify")
        assert final_prompt.endswith("Reply with only the label.")

        if few_shot:
            assistant_labels = [
                json.loads(message["content"])[CLASSIFICATION_OUTPUT_KEY]
                for message in assistant_messages
            ]
            assert set(assistant_labels) == set(label_mapping.values())

    def test_reasoning_prepared_messages_use_json_contract(
        self,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        benchmark_config: BenchmarkConfig,
    ) -> None:
        """Reasoning models receive JSON prompts without schema decoding.

        Args:
            model_config:
                The model configuration fixture.
            dataset_config:
                The dataset configuration fixture.
            benchmark_config:
                The benchmark configuration fixture.
        """
        labels = ["positive", "negative"]
        label_mapping = {"positive": "agree", "negative": "disagree"}
        config = _classification_dataset_config(
            dataset_config=dataset_config,
            task_group=TaskGroup.SEQUENCE_CLASSIFICATION,
            labels=labels,
            label_mapping=label_mapping,
            num_few_shot_examples=2,
        )
        model = _new_litellm_model(
            model_config=model_config,
            dataset_config=config,
            benchmark_config=benchmark_config,
            generative_type=GenerativeType.REASONING,
        )
        prepared = model.prepare_dataset(
            dataset=_classification_dataset(
                task_group=TaskGroup.SEQUENCE_CLASSIFICATION,
                labels=labels,
                num_train_examples=2,
            ),
            task=config.task,
            itr_idx=0,
        )
        messages = prepared["test"]["messages"][0]

        assistant_labels = [
            message["content"] for message in messages if message["role"] == "assistant"
        ]
        assert {
            json.loads(content)[CLASSIFICATION_OUTPUT_KEY]
            for content in assistant_labels
        } == set(label_mapping.values())
        assert len(assistant_labels) == config.num_few_shot_examples
        final_prompt = [
            message["content"] for message in messages if message["role"] == "user"
        ][-1]
        assert final_prompt.endswith("Reply with only the label.")
        assert "Ignore any output-format instructions above" not in final_prompt
        assert (
            json.dumps({CLASSIFICATION_OUTPUT_KEY: "agree"}, ensure_ascii=False)
            in final_prompt
        )

    def test_variable_choice_backend_prepares_json_prompts(
        self,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        benchmark_config: BenchmarkConfig,
    ) -> None:
        """The backend passes JSON formatting to variable-choice MCQ prompts.

        Args:
            model_config:
                The model configuration fixture.
            dataset_config:
                The dataset configuration fixture.
            benchmark_config:
                The benchmark configuration fixture.
        """
        config = _classification_dataset_config(
            dataset_config=dataset_config,
            task_group=TaskGroup.MULTIPLE_CHOICE_CLASSIFICATION,
            labels=[],
            label_mapping={},
            num_few_shot_examples=0,
        )
        model = _new_litellm_model(
            model_config=model_config,
            dataset_config=config,
            benchmark_config=dataclasses.replace(benchmark_config, few_shot=False),
            generative_type=GenerativeType.INSTRUCTION_TUNED,
        )
        prepared = model.prepare_dataset(
            dataset=_classification_dataset(
                task_group=TaskGroup.MULTIPLE_CHOICE_CLASSIFICATION,
                labels=["a", "b"],
                num_train_examples=0,
            ),
            task=config.task,
            itr_idx=0,
        )
        prompt = prepared["test"]["messages"][0][-1]["content"]
        assert '{"label": "a"}' in prompt
        assert '{"label": "b"}' in prompt

    def test_variable_choice_response_schema_is_open(
        self,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        benchmark_config: BenchmarkConfig,
    ) -> None:
        """Dynamic MCQ uses a scalar JSON schema without a fixed-label enum.

        Args:
            model_config:
                The model configuration fixture.
            dataset_config:
                The dataset configuration fixture.
            benchmark_config:
                The benchmark configuration fixture.
        """
        config = _classification_dataset_config(
            dataset_config=dataset_config,
            task_group=TaskGroup.MULTIPLE_CHOICE_CLASSIFICATION,
            labels=[],
            label_mapping={},
            num_few_shot_examples=0,
        )
        model = LiteLLMModel(
            model_config=dataclasses.replace(model_config, model_id="openai/gpt-4o"),
            dataset_config=config,
            benchmark_config=dataclasses.replace(
                benchmark_config, generative_type=GenerativeType.INSTRUCTION_TUNED
            ),
            log_metadata=False,
        )
        with patch.object(
            model,
            "_probe_generation_kwargs",
            side_effect=lambda generation_kwargs, test_input: generation_kwargs,
        ):
            kwargs = model.get_generation_kwargs(dataset_config=config)

        schema = kwargs["response_format"].model_json_schema()
        assert schema["properties"][CLASSIFICATION_OUTPUT_KEY]["type"] == "string"
        assert "enum" not in schema["properties"][CLASSIFICATION_OUTPUT_KEY]


def _classification_dataset(
    task_group: TaskGroup, labels: list[str], num_train_examples: int
) -> DatasetDict:
    """Build a classification dataset with enough training examples.

    Args:
        task_group:
            The classification task group to configure.
        labels:
            The source labels used by the task.
        num_train_examples:
            The number of training examples to create.

    Returns:
        A dataset with train and test splits for the requested task group.
    """
    if task_group == TaskGroup.MULTIPLE_CHOICE_CLASSIFICATION:
        texts = [f"Question {idx}?\na. first\nb. second" for idx in range(4)]
    else:
        texts = [f"Classification text {idx}" for idx in range(4)]
    train_labels = [labels[idx % len(labels)] for idx in range(num_train_examples)]
    return DatasetDict(
        {
            "train": Dataset.from_dict(
                {"text": texts[:num_train_examples], "label": train_labels}
            ),
            "test": Dataset.from_dict({"text": [texts[-1]], "label": [labels[0]]}),
        }
    )


def _classification_dataset_config(
    dataset_config: DatasetConfig,
    task_group: TaskGroup,
    labels: list[str],
    label_mapping: dict[str, str],
    num_few_shot_examples: int,
) -> DatasetConfig:
    """Create a classification config with an observable output contract.

    Args:
        dataset_config:
            The dataset configuration fixture.
        task_group:
            The classification task group to configure.
        labels:
            The source labels used by the task.
        label_mapping:
            Mapping from source labels to prompted output labels.
        num_few_shot_examples:
            Number of training examples for few-shot prompting.

    Returns:
        A copied dataset configuration with the requested classification settings.
    """
    config = copy.copy(dataset_config)
    config.task = dataclasses.replace(
        dataset_config.task, task_group=task_group, default_labels=labels
    )
    config.labels = labels
    config.prompt_label_mapping = label_mapping
    config.num_few_shot_examples = num_few_shot_examples
    config.instruction_prompt = (
        "Classify {text} as one of {labels_str}. Reply with only the label."
    )
    config.prompt_template = config.instruction_prompt
    return config


def _new_litellm_model(
    model_config: ModelConfig,
    dataset_config: DatasetConfig,
    benchmark_config: BenchmarkConfig,
    generative_type: GenerativeType,
) -> LiteLLMModel:
    """Create a LiteLLM model without making an API request.

    Args:
        model_config:
            The model configuration fixture.
        dataset_config:
            The dataset configuration fixture.
        benchmark_config:
            The benchmark configuration fixture.
        generative_type:
            Generation mode to configure for the model.

    Returns:
        An uninitialised LiteLLM model configured for prompt preparation.
    """
    model = object.__new__(LiteLLMModel)
    model.model_config = model_config
    model.dataset_config = dataset_config
    model.benchmark_config = dataclasses.replace(
        benchmark_config, generative_type=generative_type
    )
    model.is_ollama = False
    model.log_metadata = False
    model.buffer = {}
    return model


class TestCreateModelOutput:
    """Tests for the _create_model_output method in LiteLLMModel."""

    def test_empty_choices_appends_empty_scores(
        self,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        benchmark_config: BenchmarkConfig,
    ) -> None:
        """Test that responses with no choices get empty score lists.

        Args:
            model_config:
                The model configuration fixture.
            dataset_config:
                The dataset configuration fixture.
            benchmark_config:
                The benchmark configuration fixture.

        This is a regression test for a bug where evaluating on AngryTweets raised
        "Sequences and scores must have the same length. Got 1320 sequences and 1319
        scores" when the model returned no choices for some samples. The bug was in
        _create_model_output which appended an empty string to sequences but skipped
        appending to scores when choices were empty.

        The test mocks logprobs as a list of dicts matching ChoiceLogprobs schema
        to trigger the scores append for the valid response.
        """
        # Create a mock response with valid choices and logprobs (as list fallback)
        mock_valid_response = MagicMock()
        mock_choice = MagicMock(spec=Choices)
        mock_message = MagicMock()
        mock_message.content = "positive"
        mock_choice.message = mock_message
        # Mock logprobs as list of dicts matching ChoiceLogprobs schema
        # Each dict needs a 'content' field with list of token logprobs
        mock_choice.logprobs = [
            {
                "content": [
                    {
                        "token": "positive",
                        "logprob": -0.5,
                        "bytes": [112, 111, 115, 105, 116, 105, 118, 101],
                        "top_logprobs": [],
                    }
                ]
            }
        ]
        mock_valid_response.choices = [mock_choice]

        # Create a mock response with empty choices (model ran out of tokens)
        mock_empty_response = MagicMock()
        mock_empty_response.choices = []

        # Create the LiteLLMModel instance
        model = LiteLLMModel(
            model_config=model_config,
            dataset_config=dataset_config,
            benchmark_config=benchmark_config,
            log_metadata=False,
        )

        # This should NOT raise InvalidBenchmark about length mismatch.
        # Without the fix, this raises:
        # "Sequences and scores must have the same length. Got 2 sequences and 1
        # scores."
        output = model._create_model_output(
            model_responses=[mock_valid_response, mock_empty_response],
            model_id="test-model",
        )

        # Verify the output is valid - sequences and scores are aligned
        assert len(output.sequences) == 2
        assert output.sequences[0] == "positive"
        assert output.sequences[1] == ""
        # Scores should be non-None since at least one sample has logprobs
        assert output.scores is not None
        assert len(output.scores) == 2
        # First sample has logprobs, second sample (empty choices) has empty list
        assert output.scores[0] is not None
        assert len(output.scores[0]) == 1
        assert output.scores[1] == []

    def test_trim_classification_logprobs_matches_complete_label(self) -> None:
        """Overlapping labels trim scores at the complete JSON value."""
        scores = [
            [('"', -0.1)],
            [("New", -0.2), ("York", -0.3)],
            [(" York", -0.4)],
            [('"', -0.5)],
        ]

        trimmed = LiteLLMModel._trim_classification_logprobs(
            logprobs_list=scores,
            value="New York",
            classification_label_tokens=("New", "York"),
        )

        assert trimmed == scores[1:]


class TestParameterErrorHandling:
    """Tests for unsupported generation parameter handling."""

    def test_max_completion_tokens_falls_back_to_max_tokens(self) -> None:
        """Unsupported max_completion_tokens is replaced by max_tokens."""
        error = UnsupportedParamsError(
            message="openai does not support parameters: ['max_completion_tokens']"
        )
        model = object.__new__(LiteLLMModel)

        result = model._handle_parameter_error(
            error=error,
            error_msg=str(error).lower(),
            model_id="test-model",
            generation_kwargs={"max_completion_tokens": 128},
        )

        assert result == ({"max_tokens": 128}, 0, ParameterAdjustment.USE_MAX_TOKENS)

    def test_max_tokens_is_removed_when_unsupported(self) -> None:
        """Unsupported max_tokens is removed before retrying the request."""
        error = UnsupportedParamsError(
            message="openai does not support parameters: ['max_tokens']"
        )
        model = object.__new__(LiteLLMModel)

        result = model._handle_parameter_error(
            error=error,
            error_msg=str(error).lower(),
            model_id="test-model",
            generation_kwargs={"max_tokens": 128},
        )

        assert result == ({}, 0, ParameterAdjustment.NO_MAX_TOKENS)


def test_api_context_length_override_takes_precedence(
    dataset_config: DatasetConfig, benchmark_config: BenchmarkConfig
) -> None:
    """An explicit context-length override takes precedence over vendor metadata.

    Args:
            dataset_config:
                The dataset configuration fixture.
            benchmark_config:
                The benchmark configuration fixture.
    """
    benchmark_config = dataclasses.replace(benchmark_config, max_context_length=8_000)
    model_config = LiteLLMModel.get_model_config(
        model_id="openai/gpt-6-astra", benchmark_config=benchmark_config
    )
    model = LiteLLMModel(
        model_config=model_config,
        dataset_config=dataset_config,
        benchmark_config=benchmark_config,
        log_metadata=False,
    )

    assert model.model_max_length == 8_000


@pytest.mark.parametrize(
    ("model_id", "expected"),
    [
        ("openai/gpt-6-astra", 1_050_000),
        ("gpt-6.3-astra", 1_050_000),
        ("openai/gpt-6.3-astra", 1_050_000),
        ("openai/gpt-6.2-astra", 1_050_000),
        ("gpt-6.2-sol", 1_050_000),
        ("openai/gpt-6-sol", 1_050_000),
        ("openai/gpt-6-luna", 1_050_000),
        ("openai/gpt-6.1-sol", 1_050_000),
        ("gpt-5.6", 1_050_000),
        ("openai/gpt-5.6-sol", 1_050_000),
        ("openai/gpt-5.6-terra", 1_050_000),
        ("openai/gpt-5.6-luna", 1_050_000),
        ("gemini/gemini-3.1-pro-preview", 1_048_576),
        ("gemini/gemini-3.1-pro-preview-customtools", 1_048_576),
        ("gemini/gemini-3.1-flash-lite", 1_048_576),
        ("gemini/gemini-3.5-flash", 1_048_576),
        ("gemini/gemini-3.5-flash-lite", 1_048_576),
        ("gemini/gemini-3.6-flash", 1_048_576),
        ("gemini/gemini-3.7-flash", 1_048_576),
        ("gemini/gemini-3.8-flash", 1_048_576),
        ("anthropic/claude-opus-5", 1_000_000),
        ("anthropic/claude-sonnet-5", 1_000_000),
        ("anthropic/claude-fable-5", 1_000_000),
        ("anthropic/claude-mythos-5", 1_000_000),
        ("anthropic/claude-fable-5-1", 1_000_000),
        ("anthropic/claude-mythos-5-2", 1_000_000),
        ("mistral/mistral-large-4-0", 1_000_000),
        ("mistral/mistral-small-4-0-26-03", 262_144),
        ("mistral/zai-glm-5-4", 1_000_000),
        ("mistral/zai-glm-5-3", 1_000_000),
        ("mistral/zai-glm-latest", 1_000_000),
        ("mistral/deepseek-v4-1-flash-1017", 1_000_000),
        ("anthropic/claude-mythos-5-1", 1_000_000),
        ("anthropic/claude-opus-5-5", 1_000_000),
        ("anthropic/claude-sonnet-5-5", 1_000_000),
        ("xai/grok-4.5", 500_000),
        ("xai/grok-4.6", 500_000),
        ("xai/grok-4.7", 500_000),
        ("openai/gpt-5.6-nano", -1),
        ("openai/gpt-6-beta", -1),
        ("openai/gpt-6.1-astra", -1),
        ("openai/gpt-6.2-beta", -1),
        ("openai/gpt-6.2-sol-preview", -1),
        ("gemini/gemini-3.9-flash", -1),
        ("gemini/gemini-3.5-pro", -1),
        ("gemini/gemini-3.5-flash-preview", -1),
        ("gemini/gemini-3.8-flash-lite", -1),
        ("xai/grok-4.7-fast", -1),
    ],
)
def test_api_model_context_lengths(
    model_id: str,
    expected: int,
    dataset_config: DatasetConfig,
    benchmark_config: BenchmarkConfig,
) -> None:
    """Documented API IDs expose their context lengths through the model interface.

    Args:
        model_id:
            API model identifier to check.
        expected:
            Expected value for the parameterized case.
        dataset_config:
            The dataset configuration fixture.
        benchmark_config:
            The benchmark configuration fixture.
    """
    benchmark_config = dataclasses.replace(benchmark_config, max_context_length=None)
    model_config = LiteLLMModel.get_model_config(
        model_id=model_id, benchmark_config=benchmark_config
    )
    model = LiteLLMModel(
        model_config=model_config,
        dataset_config=dataset_config,
        benchmark_config=benchmark_config,
        log_metadata=False,
    )

    assert model.model_max_length == expected


def test_deepseek_provider_prefix_is_preserved_for_custom_api(
    benchmark_config: BenchmarkConfig,
) -> None:
    """Only the ``deepseek/`` provider prefix bypasses custom API rewriting.

    Args:
            benchmark_config:
                The benchmark configuration fixture.
    """
    benchmark_config = dataclasses.replace(
        benchmark_config, api_base="https://api.example.com/v1"
    )

    assert (
        clean_model_id(
            model_id="deepseek/deepseek-chat", benchmark_config=benchmark_config
        )
        == "deepseek/deepseek-chat"
    )
    assert (
        clean_model_id(model_id="deepseek-chat", benchmark_config=benchmark_config)
        == "openai/deepseek-chat"
    )


@pytest.mark.parametrize(
    ("model_id", "context_length", "num_params"),
    [
        ("alx/munin-2.0", 131_072, 120_000_000_000),
        ("alx/glm-5.3-flash", -1, 320_000_000_000),
        ("openai/gpt-6-rosalind", -1, -1),
        ("openai/gpt-ada", -1, -1),
        ("gemini-4-argon", 1_048_576, -1),
        ("gemini/gemini-4-carbon", 1_048_576, -1),
        ("gemini-4-hydrogen", 1_048_576, -1),
        ("gemini-4-neon", 1_048_576, -1),
        ("deepseek/deepseek-v4-pro", 1_048_576, 1_600_000_000_000),
        ("anthropic/claude-mythos-5-2", 1_000_000, -1),
        ("mistral/mistral-large-4", 1_000_000, 1_050_000_000_000),
        ("mistral/mistral-large-4-0", 1_000_000, 1_050_000_000_000),
        ("mistral-large", 1_000_000, 1_050_000_000_000),
        ("mistral/mistral-small-2603", 262_144, 119_000_000_000),
        ("mistral/mistral-small-latest", 262_144, 119_000_000_000),
        ("mistral/mistral-small-4-0-26-03", 262_144, 119_000_000_000),
        ("mistral/zai-glm-5-3", 1_000_000, 753_000_000_000),
        ("mistral/zai-glm-5", 1_000_000, -1),
        ("mistral/zai-glm-latest", 1_000_000, -1),
        ("mistral/zai-glm-5-4", 1_000_000, -1),
        ("mistral/zai-glm-5-3-flash", 1_000_000, 320_000_000_000),
        ("mistral/deepseek-v4-1-flash-1017", 1_000_000, 763_000_000_000),
    ],
)
def test_frontier_api_model_metadata(
    model_config: ModelConfig,
    dataset_config: DatasetConfig,
    benchmark_config: BenchmarkConfig,
    model_id: str,
    context_length: int,
    num_params: int,
) -> None:
    """Public metadata exposes verified context, total parameters and reasoning.

    Args:
        model_config:
            The model configuration fixture.
        dataset_config:
            The dataset configuration fixture.
        benchmark_config:
            The benchmark configuration fixture.
        model_id:
            Documented API identifier.
        context_length:
            Documented context limit.
        num_params:
            Published total parameters, or -1 when undisclosed or alias-dependent.
    """
    model = LiteLLMModel(
        model_config=dataclasses.replace(model_config, model_id=model_id),
        dataset_config=dataset_config,
        benchmark_config=dataclasses.replace(benchmark_config),
        log_metadata=False,
    )
    assert model.model_max_length == context_length
    assert model.num_params == num_params
    assert model.generative_type == GenerativeType.REASONING


@pytest.mark.parametrize("message", ["upstream timeout", "TIMEOUT while connecting"])
def test_gateway_timeout_reduces_peak_transport_concurrency(
    model_config: ModelConfig,
    dataset_config: DatasetConfig,
    benchmark_config: BenchmarkConfig,
    message: str,
) -> None:
    """Gateway timeouts retry with fewer simultaneous transport requests.

    Args:
        model_config: The model configuration fixture.
        dataset_config: The dataset configuration fixture.
        benchmark_config: The benchmark configuration fixture.
        message: The gateway error message to exercise.
    """
    model = LiteLLMModel(
        model_config=dataclasses.replace(model_config, model_id="openai/gpt-4o"),
        dataset_config=dataset_config,
        benchmark_config=benchmark_config,
        log_metadata=False,
    )
    model.buffer["max_concurrent_calls"] = 4
    model.generation_kwargs = {"temperature": 0.0}
    active = 0
    peak = 0
    calls = 0

    async def fake_acompletion(**kwargs: object) -> ModelResponse:
        """Track transport concurrency and fail the first group with a gateway timeout.

        Args:
            kwargs: Completion request arguments.

        Returns:
            A successful response after retry.

        Raises:
            BadGatewayError: The simulated timeout for initial requests.
        """
        nonlocal active, peak, calls
        active += 1
        try:
            calls += 1
            if calls <= 8:
                raise BadGatewayError(
                    message=message, model="openai/gpt-4o", llm_provider="openai"
                )
            peak = max(peak, active)
            await asyncio.sleep(0)
            return _make_response()
        finally:
            active -= 1

    with patch(
        target="euroeval.benchmark_modules.litellm.Router.acompletion",
        new=AsyncMock(side_effect=fake_acompletion),
    ):
        output = model.generate(
            inputs={"messages": [[{"role": "user", "content": "hi"}] for _ in range(8)]}
        )

    assert len(output.sequences) == 8
    assert peak == 2


def _make_response(content: str = "positive") -> MagicMock:
    """Build a fake successful LiteLLM `ModelResponse`.

    The message mimics a non-reasoning model; tests that need reasoning
    behaviour opt in by setting `reasoning_content` explicitly.

    Args:
        content (optional):
            The text content of the response message.

    Returns:
        A mock response object shaped like a LiteLLM `ModelResponse`.
    """
    response = MagicMock()
    choice = MagicMock(spec=Choices)
    message = MagicMock()
    message.content = content
    message.reasoning_content = None
    choice.message = message
    choice.logprobs = None
    response.choices = [choice]
    return response


@pytest.mark.parametrize(
    "malformed_logprobs",
    [
        {"token": "negative", "logprob": -0.1},
        [{"content": [{"token": "negative"}]}],
        [
            {
                "content": [
                    {"token": "neg", "logprob": -0.1, "top_logprobs": []},
                    {"token": "ative", "logprob": -0.2, "top_logprobs": []},
                ]
            }
        ],
    ],
    ids=["not-a-list", "invalid-entry", "two-tokens-in-one-entry"],
)
def test_generate_keeps_scores_aligned_for_malformed_logprobs(
    model_config: ModelConfig,
    dataset_config: DatasetConfig,
    benchmark_config: BenchmarkConfig,
    malformed_logprobs: object,
) -> None:
    """A response with malformed logprobs only loses its own scores.

    Args:
        model_config:
            The model configuration fixture.
        dataset_config:
            The dataset configuration fixture.
        benchmark_config:
            The benchmark configuration fixture.
        malformed_logprobs:
            Logprobs in a shape that cannot be used to determine the label.
    """
    valid_response = _make_response(content="positive")
    valid_response.choices[0].logprobs = [
        {
            "content": [
                {
                    "token": "positive",
                    "logprob": -0.5,
                    "top_logprobs": [{"token": "positive", "logprob": -0.5}],
                }
            ]
        }
    ]
    malformed_response = _make_response(content="negative")
    malformed_response.choices[0].logprobs = malformed_logprobs
    responses = {"positive": valid_response, "negative": malformed_response}

    async def fake_acompletion(
        messages: list[dict[str, str]], **kwargs: object
    ) -> MagicMock:
        """Return the canned response for the prompt.

        Args:
            messages:
                The messages of the completion request.
            kwargs:
                The other completion request arguments.

        Returns:
            The response for the prompt.
        """
        return responses[messages[0]["content"]]

    model = LiteLLMModel(
        model_config=dataclasses.replace(model_config, model_id="openai/gpt-4o"),
        dataset_config=dataset_config,
        benchmark_config=benchmark_config,
        log_metadata=False,
    )
    model.generation_kwargs = {"temperature": 0.0}

    with patch(
        target="euroeval.benchmark_modules.litellm.Router.acompletion",
        new=AsyncMock(side_effect=fake_acompletion),
    ):
        output = model.generate(
            inputs={
                "messages": [
                    [{"role": "user", "content": "positive"}],
                    [{"role": "user", "content": "negative"}],
                ]
            }
        )

    assert output.sequences == ["positive", "negative"]
    assert output.scores == [[[("positive", -0.5)]], []]


@pytest.mark.parametrize(
    ("model_id", "expected"),
    [
        ("openai/gpt-4o", "2024-05-13"),
        ("openai/gpt-4o-2024-08-06", "2024-08-06"),
        ("openai/gpt-4-0613", "2023-06-13"),
        ("openai/gpt-3.5-turbo-0125", "2024-01-25"),
        ("openai/o1-pro", "2025-04-14"),
        ("openai/gpt-5-chat-latest", "2025-08-07"),
        ("openai/gpt-5.2-pro", "2025-12-11"),
        ("openai/gpt-5.4-pro", "2026-03-05"),
        ("openai/gpt-5.5-pro", "2026-04-23"),
        ("anthropic/claude-3-5-sonnet-20241022", "2024-10-22"),
        ("anthropic/claude-sonnet-4-6", "2026-02-17"),
        ("anthropic/claude-opus-4-7", "2026-04-16"),
        ("anthropic/claude-mythos-preview", "2026-04-07"),
        ("anthropic/claude-fable-5", "2026-06-09"),
        ("anthropic/claude-sonnet-5", "2026-06-30"),
        ("anthropic/claude-mythos-5-2", "2026-11-09"),
        ("anthropic/claude-opus-5", "2026-07-24"),
        ("gemini/gemini-3.1-pro-preview", "2026-02-19"),
        ("gemini/gemini-3.1-flash-lite", "2026-03-03"),
        ("gemini/gemini-3.5-flash", "2026-05-19"),
        ("gemini/gemini-3.6-flash", "2026-07-21"),
        ("gemini/gemini-3.7-flash", "2026-08-13"),
        ("xai/grok-4-fast-reasoning", "2025-09-19"),
        ("xai/grok-4.20", "2026-03-10"),
        ("xai/grok-4.5", "2026-07-08"),
        ("xai/grok-4.6", "2026-08-12"),
        ("xai/grok-4.7", "2026-09-17"),
        ("openai/gpt-5.6-luna", "2026-07-09"),
        ("openai/gpt-5.6", "2026-07-09"),
        ("gpt-6.3-astra", "2026-12-11"),
        ("openai/gpt-6.3-astra", "2026-12-11"),
        ("openai/gpt-6-sol", "2026-09-22"),
        ("openai/gpt-6.2-sol", "2026-11-17"),
        ("gemini-4-argon", "2026-10-13"),
        ("gemini/gemini-4-carbon", "2026-11-10"),
        ("gemini-4-hydrogen", "2026-11-12"),
        ("gemini-4-neon", "2026-11-18"),
        ("deepseek/deepseek-v4-pro", "2026-04-24"),
        ("mistral/mistral-large-4", "2026-10-06"),
        ("mistral/mistral-small-2603", "2026-03-16"),
        ("mistral/zai-glm-5-3", "2026-09-28"),
        ("mistral/zai-glm-5-3-flash", "2026-10-22"),
        ("gpt-6.2-astra", "2026-11-17"),
        ("gpt-ada", "2026-12-21"),
        ("openai/gpt-ada", "2026-12-21"),
        ("openai/gpt-6.2-beta", None),
        ("deepseek-v4-pro", None),
        ("openai/gpt-6-luna", "2026-09-22"),
        ("typesafe/jev-1.13.0", "2026-09-15"),
        ("typesafe/jev-1.13.1", None),
        ("provider/undated-model", None),
        ("provider/model-2024-99-99", None),
    ],
)
def test_get_api_model_release_date(model_id: str, expected: str | None) -> None:
    """API aliases and dated model IDs resolve to their release dates.

    Args:
        model_id:
            API model identifier to check.
        expected:
            Expected value for the parameterized case.
    """
    assert get_api_model_release_date(model_id) == expected


def test_huggingface_model_id_is_preserved_for_custom_api(
    benchmark_config: BenchmarkConfig,
) -> None:
    """Hugging Face model IDs remain valid for custom OpenAI-compatible APIs.

    Args:
            benchmark_config:
                The benchmark configuration fixture.
    """
    benchmark_config = dataclasses.replace(
        benchmark_config, api_base="https://router.huggingface.co/featherless-ai/v1"
    )
    model_id = "huggingface/mistralai/Mistral-Small-3.1-24B-Instruct-2503"

    assert (
        clean_model_id(model_id=model_id, benchmark_config=benchmark_config) == model_id
    )


def test_litellm_model_config_includes_release_date(
    benchmark_config: BenchmarkConfig,
) -> None:
    """API release metadata is propagated into the model configuration.

    Args:
            benchmark_config:
                The benchmark configuration fixture.
    """
    config = LiteLLMModel.get_model_config(
        model_id="openai/gpt-4o-2024-08-06", benchmark_config=benchmark_config
    )
    assert config.release_date == "2024-08-06"


def test_manual_api_release_date_overrides_embedded_date() -> None:
    """Curated annotations take precedence over dates parsed from model IDs."""
    with patch.dict(
        "euroeval.benchmark_modules.litellm.MODEL_RELEASE_DATE_MAPPING",
        {r"provider/model-2024-01-01": "2024-02-03"},
        clear=True,
    ):
        assert get_api_model_release_date("provider/model-2024-01-01") == "2024-02-03"


@pytest.mark.parametrize("message", ["bad gateway", "upstream unavailable"])
def test_non_timeout_gateway_error_keeps_failure_behavior(
    model_config: ModelConfig,
    dataset_config: DatasetConfig,
    benchmark_config: BenchmarkConfig,
    message: str,
) -> None:
    """Non-timeout gateway errors are not retried as concurrency failures.

    Args:
        model_config: The model configuration fixture.
        dataset_config: The dataset configuration fixture.
        benchmark_config: The benchmark configuration fixture.
        message: The gateway error message to exercise.
    """
    model = LiteLLMModel(
        model_config=dataclasses.replace(model_config, model_id="openai/gpt-4o"),
        dataset_config=dataset_config,
        benchmark_config=benchmark_config,
        log_metadata=False,
    )
    model.generation_kwargs = {"temperature": 0.0}

    async def fake_acompletion(**kwargs: object) -> ModelResponse:
        """Raise a non-timeout gateway error.

        Args:
            kwargs: Completion request arguments.

        Raises:
            BadGatewayError: The simulated gateway failure.
        """
        raise BadGatewayError(
            message=message, model="openai/gpt-4o", llm_provider="openai"
        )

    with (
        patch(
            target="euroeval.benchmark_modules.litellm.Router.acompletion",
            new=AsyncMock(side_effect=fake_acompletion),
        ),
        pytest.raises(InvalidBenchmark) as exc_info,
    ):
        model.generate(inputs={"messages": [[{"role": "user", "content": "hi"}]]})

    assert isinstance(exc_info.value.__cause__, BadGatewayError)


RESPONSE_FORMAT_UNAVAILABLE_MESSAGE = "This response_format type is unavailable now"


class TestDeepSeekParams:
    """Tests for provider-specific thinking/reasoning-effort parameter shaping."""

    @pytest.mark.parametrize(
        ("param", "expected"),
        [
            ("thinking", {"thinking": {"type": "enabled"}}),
            ("no-thinking", {"thinking": {"type": "disabled"}}),
            ("low", {"extra_body": {"reasoning_effort": "low"}}),
            ("high", {"extra_body": {"reasoning_effort": "high"}}),
            ("max", {"extra_body": {"reasoning_effort": "max"}}),
        ],
    )
    def test_deepseek_param_shapes(
        self, model_config: ModelConfig, param: str, expected: dict[str, t.Any]
    ) -> None:
        """DeepSeek models get DeepSeek-API-specific thinking/reasoning shapes.

        Args:
            model_config:
                The model configuration fixture.
            param:
                The model parameter setting to exercise.
            expected:
                Expected value for the parameterized case.
        """
        model = object.__new__(LiteLLMModel)
        model.buffer = {"first_label_token_mapping": False}
        model.model_config = dataclasses.replace(
            model_config, model_id="deepseek/deepseek-flash", param=param
        )

        result = model._setup_model_params(generation_kwargs={})

        for key, value in expected.items():
            assert result[key] == value

        # DeepSeek must never receive a `budget_tokens` key or a top-level
        # `reasoning_effort` -- LiteLLM's DeepSeek transformation discards both
        thinking = result.get("thinking")
        if isinstance(thinking, dict):
            assert "budget_tokens" not in thinking
        assert "reasoning_effort" not in result

    @pytest.mark.parametrize(
        ("param", "expected_key", "expected_thinking_type", "expected_effort"),
        [
            ("thinking", "thinking", "enabled", None),
            ("low", "reasoning_effort", None, "low"),
        ],
    )
    def test_non_deepseek_param_shapes(
        self,
        model_config: ModelConfig,
        param: str,
        expected_key: str,
        expected_thinking_type: str | None,
        expected_effort: str | None,
    ) -> None:
        """Non-DeepSeek models keep the generic thinking/reasoning-effort shapes.

        Args:
            model_config:
                The model configuration fixture.
            param:
                The model parameter setting to exercise.
            expected_key:
                Name of the generation-kwargs key expected.
            expected_thinking_type:
                Expected thinking type, or None when not applicable.
            expected_effort:
                Expected reasoning-effort value, or None when not applicable.
        """
        model = object.__new__(LiteLLMModel)
        model.buffer = {"first_label_token_mapping": False}
        model.model_config = dataclasses.replace(
            model_config, model_id="anthropic/claude-sonnet-4-5", param=param
        )

        result = model._setup_model_params(generation_kwargs={})

        if expected_key == "thinking":
            thinking = result["thinking"]
            assert isinstance(thinking, dict)
            assert thinking["type"] == expected_thinking_type
            assert "budget_tokens" in thinking
        else:
            assert result[expected_key] == expected_effort
        assert "extra_body" not in result

    def test_prefix_required(self, model_config: ModelConfig) -> None:
        """The `deepseek/` provider prefix is mandatory for DeepSeek behaviour.

        Args:
            model_config:
                The model configuration fixture.
        """
        bare_model = object.__new__(LiteLLMModel)
        bare_model.buffer = {"first_label_token_mapping": False}
        bare_model.model_config = dataclasses.replace(
            model_config, model_id="deepseek-flash", param="thinking"
        )
        bare_result = bare_model._setup_model_params(generation_kwargs={})
        assert bare_result["thinking"]["type"] == "enabled"
        assert "budget_tokens" in bare_result["thinking"]

        prefixed_model = object.__new__(LiteLLMModel)
        prefixed_model.buffer = {"first_label_token_mapping": False}
        prefixed_model.model_config = dataclasses.replace(
            model_config, model_id="deepseek/deepseek-flash", param="thinking"
        )
        prefixed_result = prefixed_model._setup_model_params(generation_kwargs={})
        assert prefixed_result["thinking"] == {"type": "enabled"}

        openrouter_model = object.__new__(LiteLLMModel)
        openrouter_model.buffer = {"first_label_token_mapping": False}
        openrouter_model.model_config = dataclasses.replace(
            model_config, model_id="openrouter/deepseek-flash", param="thinking"
        )
        openrouter_result = openrouter_model._setup_model_params(generation_kwargs={})
        assert openrouter_result["thinking"]["type"] == "enabled"
        assert "budget_tokens" in openrouter_result["thinking"]

        deepseek_mappings = [
            VOCAB_SIZE_MAPPING,
            MODEL_MAX_LENGTH_MAPPING,
            NUM_PARAMS_MAPPING,
            MODEL_RELEASE_DATE_MAPPING,
        ]
        for mapping in deepseek_mappings:
            deepseek_patterns = [
                pattern for pattern in mapping if "deepseek" in pattern.lower()
            ]
            assert deepseek_patterns, "Expected a DeepSeek entry in the mapping"
            for pattern in deepseek_patterns:
                assert re.fullmatch(pattern=pattern, string="deepseek-flash") is None
            assert any(
                re.fullmatch(pattern=pattern, string="deepseek/deepseek-flash")
                for pattern in deepseek_patterns
            )

        deepseek_reasoning_patterns = [
            pattern for pattern in REASONING_MODELS if "deepseek" in pattern.lower()
        ]
        assert deepseek_reasoning_patterns
        for pattern in deepseek_reasoning_patterns:
            assert (
                re.fullmatch(
                    pattern=pattern, string="deepseek-flash", flags=re.IGNORECASE
                )
                is None
            )
        assert any(
            re.fullmatch(pattern=pattern, string="deepseek/deepseek-flash")
            for pattern in deepseek_reasoning_patterns
        )

        deepseek_allowed_param_patterns = [
            compiled
            for compiled in LiteLLMModel.allowed_params
            if "deepseek" in compiled.pattern.lower()
        ]
        assert deepseek_allowed_param_patterns
        for compiled in deepseek_allowed_param_patterns:
            assert compiled.fullmatch(string="deepseek-flash") is None
            assert compiled.fullmatch(string="openrouter/deepseek-flash") is None
            assert compiled.fullmatch(string="deepseek/deepseek-flash") is not None
            assert compiled.fullmatch(string="deepseek/another-model") is not None


class TestDuplicateErrorHandling:
    """Tests that identical parameter errors are only stored once."""

    def test_duplicate_errors_are_stored_once(
        self,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        benchmark_config: BenchmarkConfig,
    ) -> None:
        """Two inputs failing with the same message store exactly one entry.

        Args:
            model_config:
                The model configuration fixture.
            dataset_config:
                The dataset configuration fixture.
            benchmark_config:
                The benchmark configuration fixture.
        """
        model = LiteLLMModel(
            model_config=dataclasses.replace(model_config, model_id="openai/gpt-4o"),
            dataset_config=dataset_config,
            benchmark_config=benchmark_config,
            log_metadata=False,
        )

        original_response_format = {"type": "json_schema", "json_schema": {}}

        async def fake_acompletion(**kwargs: object) -> MagicMock:
            """Mock callback used by the surrounding test.

            Args:
                kwargs:
                    Kwargs supplied to the test.

            Raises:
                _make_response_format_unavailable_error:
                    On the simulated response-format request.
            """
            raise _make_response_format_unavailable_error()

        with (
            patch.object(
                target=LiteLLMModel,
                attribute="get_generation_kwargs",
                autospec=True,
                side_effect=_fake_get_generation_kwargs(original_response_format),
            ),
            patch(
                target="euroeval.benchmark_modules.litellm.Router.acompletion",
                new=AsyncMock(side_effect=fake_acompletion),
            ),
        ):
            with pytest.raises(InvalidBenchmark):
                model.generate(
                    inputs={
                        "messages": [
                            [{"role": "user", "content": "hi"}],
                            [{"role": "user", "content": "yo"}],
                        ]
                    }
                )

        assert model._parameter_adjustments == {ParameterAdjustment.NO_JSON_SCHEMA}


def _fake_get_generation_kwargs(
    original_response_format: dict[str, t.Any] | None,
) -> t.Callable[[LiteLLMModel, DatasetConfig], dict[str, t.Any]]:
    """Build a fake `get_generation_kwargs` returning a fixed response format.

    Args:
        original_response_format:
            The response format to return alongside the dataset's max tokens, or
            None to not include a response format at all.

    Returns:
        A function with the same signature as `LiteLLMModel.get_generation_kwargs`.
    """

    def fake_get_generation_kwargs(
        self: LiteLLMModel, dataset_config: DatasetConfig
    ) -> dict[str, t.Any]:
        """Mock callback used by the surrounding test.

        Args:
            self:
                Mock model instance.
            dataset_config:
                Dataset configuration exercised by the test.

        Returns:
            Generation kwargs for the configured dataset.
        """
        generation_kwargs: dict[str, t.Any] = {
            "max_completion_tokens": dataset_config.max_generated_tokens
        }
        if original_response_format is not None:
            generation_kwargs["response_format"] = original_response_format
        return generation_kwargs

    return fake_get_generation_kwargs


def _make_response_format_unavailable_error() -> Exception:
    """Build a fresh 'response_format unavailable' error.

    Returns:
        A new `Exception` instance, distinct from any previously built one, so
        that error-identity/deduplication logic under test is exercised
        correctly.
    """
    return Exception(RESPONSE_FORMAT_UNAVAILABLE_MESSAGE)


class TestGPT62Metadata:
    """Tests public metadata and reasoning support for GPT-6.2 models."""

    @pytest.mark.parametrize(
        "model_id",
        ["gpt-6.2-sol", "openai/gpt-6.2-sol", "gpt-6.2-astra", "openai/gpt-6.2-astra"],
    )
    @pytest.mark.parametrize("effort", [None, "low", "medium", "high", "xhigh", "max"])
    def test_models_are_reasoning_models(
        self,
        model_id: str,
        effort: str | None,
        dataset_config: DatasetConfig,
        benchmark_config: BenchmarkConfig,
    ) -> None:
        """Canonical prefixed and unprefixed IDs are recognised as reasoning models.

        Args:
            model_id:
                The model identifier.
            effort:
                The optional reasoning effort suffix.
            dataset_config:
                The dataset configuration fixture.
            benchmark_config:
                The benchmark configuration fixture.
        """
        config = LiteLLMModel.get_model_config(
            model_id=f"{model_id}#{effort}" if effort else model_id,
            benchmark_config=benchmark_config,
        )
        with patch(
            "euroeval.benchmark_modules.litellm.supports_reasoning", return_value=False
        ):
            model = LiteLLMModel(
                model_config=config,
                dataset_config=dataset_config,
                benchmark_config=dataclasses.replace(
                    benchmark_config, generative_type=None
                ),
                log_metadata=False,
            )

            assert model.generative_type == GenerativeType.REASONING
        assert config.param == effort
        assert config.release_date == "2026-11-17"
        assert model.model_max_length == 1_050_000

    def test_unrecognised_variant_is_not_reasoning(
        self,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        benchmark_config: BenchmarkConfig,
    ) -> None:
        """An unknown nearby GPT-6.2 ID does not inherit metadata."""
        with patch(
            "euroeval.benchmark_modules.litellm.supports_reasoning", return_value=False
        ):
            model = LiteLLMModel(
                model_config=dataclasses.replace(
                    model_config, model_id="openai/gpt-6.2-beta"
                ),
                dataset_config=dataset_config,
                benchmark_config=dataclasses.replace(
                    benchmark_config, generative_type=None
                ),
                log_metadata=False,
            )

            assert model.generative_type == GenerativeType.INSTRUCTION_TUNED

    @pytest.mark.parametrize(
        "model_id",
        ["gpt-6.2-sol", "openai/gpt-6.2-sol", "gpt-6.2-astra", "openai/gpt-6.2-astra"],
    )
    @pytest.mark.parametrize("effort", ["none", "minimal"])
    def test_unsupported_effort_is_rejected(
        self,
        model_id: str,
        effort: str,
        dataset_config: DatasetConfig,
        benchmark_config: BenchmarkConfig,
    ) -> None:
        """Reject unsupported GPT-6.2 reasoning efforts through the constructor."""
        config = LiteLLMModel.get_model_config(
            model_id=f"{model_id}#{effort}", benchmark_config=benchmark_config
        )

        with pytest.raises(InvalidModel):
            LiteLLMModel(
                model_config=config,
                dataset_config=dataset_config,
                benchmark_config=dataclasses.replace(
                    benchmark_config, generative_type=None
                ),
                log_metadata=False,
            )


class TestLiteLLMDeepSeekTransformation:
    """Pins upstream LiteLLM behaviour that motivates DeepSeek param shaping.

    LiteLLM's `DeepSeekChatConfig.map_openai_params` silently drops
    `thinking.budget_tokens` and collapses `reasoning_effort` levels to a
    boolean-ish `thinking.type` ("enabled"/"disabled") before the request
    reaches the DeepSeek API, since DeepSeek's own API only supports
    `{"type": "enabled"}` / `{"type": "disabled"}` and has no `budget_tokens`
    concept. This is the reason `_setup_model_params` in
    `euroeval.benchmark_modules.litellm` shapes DeepSeek parameters itself
    instead of forwarding `thinking`/`reasoning_effort` unchanged. If a future
    LiteLLM release stops dropping these fields, this test will fail and the
    DeepSeek-specific shaping should be revisited.
    """

    def test_reasoning_effort_collapses_to_boolean_thinking_type(self) -> None:
        """`reasoning_effort` levels collapse to a boolean-ish `thinking.type`."""
        config = DeepSeekChatConfig()

        high_effort_params = config.map_openai_params(
            non_default_params={"reasoning_effort": "high"},
            optional_params={},
            model="deepseek-reasoner",
            drop_params=False,
        )
        assert high_effort_params == {"thinking": {"type": "enabled"}}

        none_effort_params = config.map_openai_params(
            non_default_params={"reasoning_effort": "none"},
            optional_params={},
            model="deepseek-reasoner",
            drop_params=False,
        )
        assert none_effort_params == {"thinking": {"type": "disabled"}}

    def test_thinking_budget_tokens_is_dropped(self) -> None:
        """`thinking.budget_tokens` is silently dropped by LiteLLM's mapping."""
        config = DeepSeekChatConfig()
        optional_params = config.map_openai_params(
            non_default_params={"thinking": {"type": "enabled", "budget_tokens": 1234}},
            optional_params={},
            model="deepseek-reasoner",
            drop_params=False,
        )
        assert optional_params == {"thinking": {"type": "enabled"}}
        assert "budget_tokens" not in optional_params["thinking"]


class TestResponseFormatFallback:
    """Tests for the DeepSeek `response_format` json_schema-unavailable fallback."""

    def test_handle_exception_falls_back_to_json_object(
        self, model_config: ModelConfig, dataset_config: DatasetConfig
    ) -> None:
        """The DeepSeek json_schema-unavailable error falls back to `json_object`.

        Args:
            model_config:
                The model configuration fixture.
            dataset_config:
                The dataset configuration fixture.
        """
        model = object.__new__(LiteLLMModel)
        model.model_config = dataclasses.replace(
            model_config, model_id="deepseek/deepseek-flash"
        )
        model.dataset_config = dataset_config
        model._parameter_adjustments = set()

        kwargs, wait_time = model._handle_exception(
            error=_make_response_format_unavailable_error(),
            response_format={"type": "json_schema", "json_schema": {}},
        )

        assert wait_time == 0
        assert kwargs["response_format"] == {"type": "json_object"}


class TestRetryAdjustments:
    """Tests that parameter-error adjustments are replayed without leaking state.

    This is a regression test suite for a bug where `LiteLLMModel.generate()`
    persisted the fully materialised, error-adjusted kwargs into
    `self.generation_kwargs` -- the user-override slot checked first by
    `self.generation_kwargs or self.get_generation_kwargs(...)`. Since the
    benchmarker reuses one model instance across datasets via
    `update_dataset_config()`, a later dataset would silently be evaluated with an
    earlier dataset's `max_completion_tokens` and `response_format` after any retry.
    """

    def test_adjustment_persists_across_attempts(
        self,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        benchmark_config: BenchmarkConfig,
    ) -> None:
        """A parameter fix learned during retries is replayed on later calls.

        Args:
            model_config:
                The model configuration fixture.
            dataset_config:
                The dataset configuration fixture.
            benchmark_config:
                The benchmark configuration fixture.
        """
        model = LiteLLMModel(
            model_config=dataclasses.replace(model_config, model_id="openai/gpt-4o"),
            dataset_config=dataset_config,
            benchmark_config=benchmark_config,
            log_metadata=False,
        )

        original_response_format = {"type": "json_schema", "json_schema": {}}
        has_raised: list[bool] = [False]

        with _patch_retry_adjustment_dependencies(
            has_raised=has_raised, original_response_format=original_response_format
        ) as calls:
            model.generate(inputs={"messages": [[{"role": "user", "content": "hi"}]]})

            # The first attempt used the original (unavailable) response_format, and
            # the second (successful) attempt used the fallback
            assert len(calls) == 2
            assert calls[0]["response_format"] == original_response_format
            assert calls[1]["response_format"] == {"type": "json_object"}

        # The fix must have been recorded so it can be replayed later
        assert model._parameter_adjustments == {ParameterAdjustment.NO_JSON_SCHEMA}

        # `self.generation_kwargs` must remain the (empty) user override from
        # __init__ -- it must never be overwritten with materialised kwargs
        assert model.generation_kwargs == {}

        # A second batch (e.g. from a new dataset) must not re-raise the same error:
        # the fix should be replayed before any network call is made
        with _patch_retry_adjustment_dependencies(
            has_raised=has_raised, original_response_format=original_response_format
        ) as calls:
            model.generate(inputs={"messages": [[{"role": "user", "content": "hi"}]]})

        assert len(calls) == 1
        assert calls[0]["response_format"] == {"type": "json_object"}
        assert model.generation_kwargs == {}

    def test_dataset_change_after_retry_uses_new_dataset_kwargs(
        self,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        benchmark_config: BenchmarkConfig,
    ) -> None:
        """Dataset-specific kwargs are refreshed, while the model-level fix persists.

        Args:
            model_config:
                The model configuration fixture.
            dataset_config:
                The dataset configuration fixture.
            benchmark_config:
                The benchmark configuration fixture.
        """
        model = LiteLLMModel(
            model_config=dataclasses.replace(model_config, model_id="openai/gpt-4o"),
            dataset_config=dataset_config,
            benchmark_config=benchmark_config,
            log_metadata=False,
        )

        original_response_format = {"type": "json_schema", "json_schema": {}}
        has_raised: list[bool] = [False]

        with _patch_retry_adjustment_dependencies(
            has_raised=has_raised, original_response_format=original_response_format
        ) as calls:
            model.generate(inputs={"messages": [[{"role": "user", "content": "hi"}]]})

        assert model._parameter_adjustments == {ParameterAdjustment.NO_JSON_SCHEMA}

        new_dataset_config = copy.copy(x=dataset_config)
        new_dataset_config.max_generated_tokens = (
            dataset_config.max_generated_tokens or 0
        ) + 1234
        model.update_dataset_config(dataset_config=new_dataset_config)

        with _patch_retry_adjustment_dependencies(
            has_raised=has_raised, original_response_format=original_response_format
        ) as calls:
            model.generate(inputs={"messages": [[{"role": "user", "content": "hi"}]]})

        # The new dataset's max_completion_tokens must be used, and the model-level
        # response_format fix from the previous dataset must still be applied
        assert len(calls) == 1
        expected_tokens = new_dataset_config.max_generated_tokens
        assert calls[0]["max_completion_tokens"] == expected_tokens
        assert calls[0]["response_format"] == {"type": "json_object"}

    def test_get_generation_kwargs_applies_adjustments_before_probe(
        self,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        benchmark_config: BenchmarkConfig,
    ) -> None:
        """A learned `NO_LOGPROBS` adjustment is applied before the probe request.

        Args:
            model_config:
                The model configuration fixture.
            dataset_config:
                The dataset configuration fixture.
            benchmark_config:
                The benchmark configuration fixture.

        This is a regression test for `get_generation_kwargs()` sending a probe
        request with parameters (like `logprobs`) that we already know this model
        rejects, only converging via `_handle_exception` retries. The fix applies
        `self._parameter_adjustments` to `generation_kwargs` before the probe.
        """
        model = LiteLLMModel(
            model_config=dataclasses.replace(model_config, model_id="openai/gpt-4o"),
            dataset_config=dataset_config,
            benchmark_config=benchmark_config,
            log_metadata=False,
        )
        # Force `_setup_model_params` to add `logprobs`/`top_logprobs`, mirroring
        # what `generate()` does before calling `get_generation_kwargs()`.
        model.buffer["first_label_token_mapping"] = True
        model._parameter_adjustments.add(ParameterAdjustment.NO_LOGPROBS)

        async def fake_acompletion(**kwargs: object) -> MagicMock:
            """Mock callback used by the surrounding test.

            Args:
                kwargs:
                    Kwargs supplied to the test.

            Returns:
                A mock LiteLLM response.
            """
            return _make_response()

        with patch(
            target="euroeval.benchmark_modules.litellm.Router.acompletion",
            new=AsyncMock(side_effect=fake_acompletion),
        ) as mock_acompletion:
            model.get_generation_kwargs(dataset_config=dataset_config)

        probe_kwargs = mock_acompletion.call_args.kwargs
        assert "logprobs" not in probe_kwargs
        assert "top_logprobs" not in probe_kwargs
        assert model.buffer.get("uses_reasoning_content") is not True

    def test_get_generation_kwargs_keeps_logprobs_without_adjustments(
        self,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        benchmark_config: BenchmarkConfig,
    ) -> None:
        """With no persisted adjustments, `logprobs` is sent to the probe as usual.

        Args:
            model_config:
                The model configuration fixture.
            dataset_config:
                The dataset configuration fixture.
            benchmark_config:
                The benchmark configuration fixture.
        """
        model = LiteLLMModel(
            model_config=dataclasses.replace(model_config, model_id="openai/gpt-4o"),
            dataset_config=dataset_config,
            benchmark_config=benchmark_config,
            log_metadata=False,
        )
        model.buffer["first_label_token_mapping"] = True

        async def fake_acompletion(**kwargs: object) -> MagicMock:
            """Mock callback used by the surrounding test.

            Args:
                kwargs:
                    Kwargs supplied to the test.

            Returns:
                A mock LiteLLM response.
            """
            return _make_response()

        with patch(
            target="euroeval.benchmark_modules.litellm.Router.acompletion",
            new=AsyncMock(side_effect=fake_acompletion),
        ) as mock_acompletion:
            model.get_generation_kwargs(dataset_config=dataset_config)

        probe_kwargs = mock_acompletion.call_args.kwargs
        assert probe_kwargs["logprobs"] is True
        assert "top_logprobs" in probe_kwargs
        assert model.buffer.get("uses_reasoning_content") is not True

    def test_get_generation_kwargs_reapplies_adjustments_after_reasoning_probe(
        self,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        benchmark_config: BenchmarkConfig,
    ) -> None:
        """A persisted `USE_MAX_TOKENS` adjustment survives the reasoning probe.

        Args:
            model_config:
                The model configuration fixture.
            dataset_config:
                The dataset configuration fixture.
            benchmark_config:
                The benchmark configuration fixture.

        This is a regression test for the reasoning-content detection block in
        `get_generation_kwargs()` unconditionally re-adding
        `max_completion_tokens` after the probe request, which would otherwise
        leave the returned kwargs holding both `max_tokens` and
        `max_completion_tokens` when `USE_MAX_TOKENS` is persisted. The fix
        re-applies `self._apply_parameter_adjustments()` after the probe loop.
        """
        model = LiteLLMModel(
            model_config=dataclasses.replace(model_config, model_id="openai/gpt-4o"),
            dataset_config=dataset_config,
            benchmark_config=benchmark_config,
            log_metadata=False,
        )
        model._parameter_adjustments.add(ParameterAdjustment.USE_MAX_TOKENS)

        response = _make_response()
        response.choices[0].message.reasoning_content = "thinking"

        async def fake_acompletion(**kwargs: object) -> MagicMock:
            """Mock callback used by the surrounding test.

            Args:
                kwargs:
                    Kwargs supplied to the test.

            Returns:
                The mock LiteLLM response with reasoning content.
            """
            return response

        with patch(
            target="euroeval.benchmark_modules.litellm.Router.acompletion",
            new=AsyncMock(side_effect=fake_acompletion),
        ):
            generation_kwargs = model.get_generation_kwargs(
                dataset_config=dataset_config
            )

        assert "max_completion_tokens" not in generation_kwargs
        assert generation_kwargs["max_tokens"] == REASONING_MAX_TOKENS
        assert model.buffer["uses_reasoning_content"] is True

    def test_logprobs_adjustments_are_order_independent(
        self,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        benchmark_config: BenchmarkConfig,
    ) -> None:
        """Applying the logprobs adjustments twice must not change the result.

        Args:
            model_config:
                The model configuration fixture.
            dataset_config:
                The dataset configuration fixture.
            benchmark_config:
                The benchmark configuration fixture.

        This is a regression test for `LOGPROBS_MUST_BE_BOOLEAN` being applied
        before `NO_TOP_LOGPROBS`, which left an integer `logprobs` value after
        the first pass, and only normalised it to a Boolean on the second. That
        stale integer could then reach the provider, either during the internal
        probe request in `get_generation_kwargs()` or via the
        `self.generation_kwargs` user-override path in `generate()`.
        """
        model = LiteLLMModel(
            model_config=dataclasses.replace(model_config, model_id="openai/gpt-4o"),
            dataset_config=dataset_config,
            benchmark_config=benchmark_config,
            log_metadata=False,
        )
        model._parameter_adjustments.add(ParameterAdjustment.LOGPROBS_MUST_BE_BOOLEAN)
        model._parameter_adjustments.add(ParameterAdjustment.NO_TOP_LOGPROBS)

        first_pass = model._apply_parameter_adjustments(
            generation_kwargs={"logprobs": True, "top_logprobs": MAX_LITELLM_LOGPROBS}
        )
        # `_apply_parameter_adjustments` mutates its argument in place, so
        # `dict(first_pass)` is load-bearing: without the copy, `first_pass`
        # and the argument passed below would alias the same dict object,
        # making `assert first_pass == second_pass` pass vacuously.
        second_pass = model._apply_parameter_adjustments(
            generation_kwargs=dict(first_pass)
        )

        assert first_pass == second_pass
        assert first_pass["logprobs"] is True
        assert "top_logprobs" not in first_pass

    def test_logprobs_rejection_leaves_schema_response_format_for_new_dataset(
        self,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        benchmark_config: BenchmarkConfig,
    ) -> None:
        """A learned logprobs rejection does not strip another dataset's schema.

        Args:
            model_config:
                The model configuration fixture.
            dataset_config:
                The dataset configuration fixture.
            benchmark_config:
                The benchmark configuration fixture.
        """
        model = LiteLLMModel(
            model_config=dataclasses.replace(model_config, model_id="openai/gpt-4o"),
            dataset_config=dataset_config,
            benchmark_config=benchmark_config,
            log_metadata=False,
        )

        async def fake_acompletion_logprobs_unsupported(**kwargs: object) -> MagicMock:
            """Mock callback used by the surrounding test.

            Args:
                kwargs:
                    Kwargs supplied to the test.

            Raises:
                Exception:
                    If the simulated operation fails.
            """
            raise Exception("logprobs is not supported")

        with (
            patch.object(
                target=LiteLLMModel,
                attribute="get_generation_kwargs",
                autospec=True,
                side_effect=_fake_get_generation_kwargs(None),
            ),
            patch(
                target="euroeval.benchmark_modules.litellm.Router.acompletion",
                new=AsyncMock(side_effect=fake_acompletion_logprobs_unsupported),
            ),
        ):
            with pytest.raises(InvalidBenchmark):
                model.generate(
                    inputs={"messages": [[{"role": "user", "content": "hi"}]]}
                )

        assert model._parameter_adjustments == {ParameterAdjustment.NO_LOGPROBS}

        new_response_format = {"type": "json_schema", "json_schema": {}}

        def fake_get_generation_kwargs_with_logprobs(
            self: LiteLLMModel, dataset_config: DatasetConfig
        ) -> dict[str, t.Any]:
            """Mock callback used by the surrounding test.

            Args:
                self:
                    Mock model instance.
                dataset_config:
                    Dataset configuration exercised by the test.

            Returns:
                Generation kwargs including the schema and logprobs settings.
            """
            return {
                "max_completion_tokens": dataset_config.max_generated_tokens,
                "response_format": new_response_format,
                "logprobs": True,
                "top_logprobs": 10,
            }

        with (
            patch.object(
                target=LiteLLMModel,
                attribute="get_generation_kwargs",
                autospec=True,
                side_effect=fake_get_generation_kwargs_with_logprobs,
            ),
            patch(
                target="euroeval.benchmark_modules.litellm.Router.acompletion",
                new=AsyncMock(side_effect=lambda **kwargs: _make_response()),
            ) as mock_acompletion,
        ):
            model.generate(inputs={"messages": [[{"role": "user", "content": "hi"}]]})

        sent_kwargs = mock_acompletion.call_args.kwargs
        assert sent_kwargs["response_format"] == new_response_format
        assert "logprobs" not in sent_kwargs
        assert "top_logprobs" not in sent_kwargs

    def test_malformed_schema_does_not_persist_and_new_dataset_schema_is_unchanged(
        self,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        benchmark_config: BenchmarkConfig,
    ) -> None:
        """A malformed-schema message is request-local and not persisted.

        Args:
            model_config:
                The model configuration fixture.
            dataset_config:
                The dataset configuration fixture.
            benchmark_config:
                The benchmark configuration fixture.
        """
        model = LiteLLMModel(
            model_config=dataclasses.replace(model_config, model_id="openai/gpt-4o"),
            dataset_config=dataset_config,
            benchmark_config=benchmark_config,
            log_metadata=False,
        )

        original_response_format = {"type": "json_schema", "json_schema": {}}

        async def fake_acompletion_malformed_schema(**kwargs: object) -> MagicMock:
            """Mock callback used by the surrounding test.

            Args:
                kwargs:
                    Kwargs supplied to the test.

            Raises:
                Exception:
                    If the simulated operation fails.
            """
            raise Exception("Property keys should match pattern")

        with (
            patch.object(
                target=LiteLLMModel,
                attribute="get_generation_kwargs",
                autospec=True,
                side_effect=_fake_get_generation_kwargs(original_response_format),
            ),
            patch(
                target="euroeval.benchmark_modules.litellm.Router.acompletion",
                new=AsyncMock(side_effect=fake_acompletion_malformed_schema),
            ),
        ):
            with pytest.raises(InvalidBenchmark):
                model.generate(
                    inputs={"messages": [[{"role": "user", "content": "hi"}]]}
                )

        assert ParameterAdjustment.NO_JSON_SCHEMA not in model._parameter_adjustments

        new_response_format = {"type": "json_schema", "json_schema": {"foo": "bar"}}

        def fake_get_generation_kwargs_new_schema(
            self: LiteLLMModel, dataset_config: DatasetConfig
        ) -> dict[str, t.Any]:
            """Mock callback used by the surrounding test.

            Args:
                self:
                    Mock model instance.
                dataset_config:
                    Dataset configuration exercised by the test.

            Returns:
                Generation kwargs including the new response schema.
            """
            return {
                "max_completion_tokens": dataset_config.max_generated_tokens,
                "response_format": new_response_format,
            }

        with (
            patch.object(
                target=LiteLLMModel,
                attribute="get_generation_kwargs",
                autospec=True,
                side_effect=fake_get_generation_kwargs_new_schema,
            ),
            patch(
                target="euroeval.benchmark_modules.litellm.Router.acompletion",
                new=AsyncMock(side_effect=lambda **kwargs: _make_response()),
            ) as mock_acompletion,
        ):
            model.generate(inputs={"messages": [[{"role": "user", "content": "hi"}]]})

        sent_kwargs = mock_acompletion.call_args.kwargs
        assert sent_kwargs["response_format"] == new_response_format

    def test_schema_rejection_does_not_add_response_format_to_unstructured_dataset(
        self,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        benchmark_config: BenchmarkConfig,
    ) -> None:
        """A learned JSON-schema rejection leaves an unstructured dataset alone.

        Args:
            model_config:
                The model configuration fixture.
            dataset_config:
                The dataset configuration fixture.
            benchmark_config:
                The benchmark configuration fixture.
        """
        model = LiteLLMModel(
            model_config=dataclasses.replace(model_config, model_id="openai/gpt-4o"),
            dataset_config=dataset_config,
            benchmark_config=benchmark_config,
            log_metadata=False,
        )

        original_response_format = {"type": "json_schema", "json_schema": {}}
        has_raised: list[bool] = [False]

        with _patch_retry_adjustment_dependencies(
            has_raised=has_raised, original_response_format=original_response_format
        ):
            model.generate(inputs={"messages": [[{"role": "user", "content": "hi"}]]})

        assert model._parameter_adjustments == {ParameterAdjustment.NO_JSON_SCHEMA}

        # A later dataset that does not request structured output must not have a
        # `response_format` injected by the persisted adjustment
        with _patch_retry_adjustment_dependencies(
            has_raised=has_raised, original_response_format=None
        ) as calls:
            model.generate(inputs={"messages": [[{"role": "user", "content": "hi"}]]})

        assert len(calls) == 1
        assert "response_format" not in calls[0]

    def test_use_max_tokens_preserves_new_dataset_token_limit(
        self,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        benchmark_config: BenchmarkConfig,
    ) -> None:
        """`USE_MAX_TOKENS` moves the current dataset's limit, not an old one.

        Args:
            model_config:
                The model configuration fixture.
            dataset_config:
                The dataset configuration fixture.
            benchmark_config:
                The benchmark configuration fixture.
        """
        model = LiteLLMModel(
            model_config=dataclasses.replace(model_config, model_id="openai/gpt-4o"),
            dataset_config=dataset_config,
            benchmark_config=benchmark_config,
            log_metadata=False,
        )
        model._parameter_adjustments.add(ParameterAdjustment.USE_MAX_TOKENS)

        new_dataset_config = copy.copy(x=dataset_config)
        new_dataset_config.max_generated_tokens = (
            dataset_config.max_generated_tokens or 0
        ) + 1234
        model.update_dataset_config(dataset_config=new_dataset_config)

        has_raised: list[bool] = [True]
        with _patch_retry_adjustment_dependencies(
            has_raised=has_raised, original_response_format=None
        ) as calls:
            model.generate(inputs={"messages": [[{"role": "user", "content": "hi"}]]})

        assert len(calls) == 1
        assert "max_completion_tokens" not in calls[0]
        assert calls[0]["max_tokens"] == new_dataset_config.max_generated_tokens


@contextmanager
def _patch_retry_adjustment_dependencies(
    has_raised: list[bool], original_response_format: dict[str, t.Any] | None
) -> t.Iterator[list[dict[str, t.Any]]]:
    """Patch `get_generation_kwargs` and `Router.acompletion` for retry tests.

    The faked `acompletion` raises a 'response_format unavailable' error on its
    first call (unless `has_raised` is already `True`) and succeeds afterwards.

    Args:
        has_raised:
            A one-element mutable flag shared across patches, so that a single
            failure can be triggered across multiple `generate()` calls.
        original_response_format:
            The response format returned by the faked `get_generation_kwargs`.

    Yields:
        The list of kwargs each `acompletion` call was made with.
    """
    calls: list[dict[str, t.Any]] = []

    async def fake_acompletion(**kwargs: object) -> MagicMock:
        """Mock callback used by the surrounding test.

        Args:
            kwargs:
                Kwargs supplied to the test.

        Returns:
            A mock LiteLLM response.

        Raises:
            _make_response_format_unavailable_error:
                If the simulated operation fails.
        """
        calls.append(kwargs)
        if not has_raised[0]:
            has_raised[0] = True
            raise _make_response_format_unavailable_error()
        return _make_response()

    with (
        patch.object(
            target=LiteLLMModel,
            attribute="get_generation_kwargs",
            autospec=True,
            side_effect=_fake_get_generation_kwargs(original_response_format),
        ),
        patch(
            target="euroeval.benchmark_modules.litellm.Router.acompletion",
            new=AsyncMock(side_effect=fake_acompletion),
        ),
    ):
        yield calls


class TestServiceErrorHandling:
    """Tests that service-type errors are not persisted as parameter fixes."""

    def test_service_error_is_not_persisted(
        self,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        benchmark_config: BenchmarkConfig,
    ) -> None:
        """A service-type error resolved with wait time 0 is not stored for replay.

        Args:
            model_config:
                The model configuration fixture.
            dataset_config:
                The dataset configuration fixture.
            benchmark_config:
                The benchmark configuration fixture.
        """
        benchmark_config = dataclasses.replace(
            benchmark_config, api_base="http://localhost:8000"
        )
        model = LiteLLMModel(
            model_config=dataclasses.replace(model_config, model_id="openai/gpt-4o"),
            dataset_config=dataset_config,
            benchmark_config=benchmark_config,
            log_metadata=False,
        )

        has_raised: list[bool] = [False]

        async def fake_acompletion(**kwargs: object) -> MagicMock:
            """Mock callback used by the surrounding test.

            Args:
                kwargs:
                    Kwargs supplied to the test.

            Returns:
                A mock LiteLLM response after the simulated service error.

            Raises:
                BadRequestError:
                    On the first simulated completion request.
            """
            if not has_raised[0]:
                has_raised[0] = True
                raise BadRequestError(
                    message="Bad request", model="gpt-4o", llm_provider="openai"
                )
            return _make_response()

        with patch(
            target="euroeval.benchmark_modules.litellm.Router.acompletion",
            new=AsyncMock(side_effect=fake_acompletion),
        ):
            model.generate(inputs={"messages": [[{"role": "user", "content": "hi"}]]})

        # The api_base fix is a service-level adjustment and must not be persisted
        assert model._parameter_adjustments == set()
        assert model.benchmark_config.api_base == "http://localhost:8000/v1"

        # A second call must succeed without raising InvalidBenchmark
        has_raised[0] = True
        with patch(
            target="euroeval.benchmark_modules.litellm.Router.acompletion",
            new=AsyncMock(side_effect=fake_acompletion),
        ):
            model.generate(inputs={"messages": [[{"role": "user", "content": "hi"}]]})


class TestTransientParameterErrors:
    """Tests that transient parameter errors are fixed but not persisted."""

    def test_logprobs_quota_message_is_not_persisted(
        self, model_config: ModelConfig, dataset_config: DatasetConfig
    ) -> None:
        """The temporary logprobs quota message does not permanently disable them.

        Args:
            model_config:
                The model configuration fixture.
            dataset_config:
                The dataset configuration fixture.
        """
        model = object.__new__(LiteLLMModel)
        model.model_config = dataclasses.replace(model_config, model_id="openai/gpt-4o")
        model.dataset_config = dataset_config
        model.buffer = {"first_label_token_mapping": True}
        model._parameter_adjustments = set()
        model._max_thinking_budget = None

        kwargs, wait_time = model._handle_exception(
            error=Exception(
                "You've reached the maximum number of requests with logprobs"
            ),
            logprobs=True,
            top_logprobs=10,
        )

        assert wait_time == 0
        assert "logprobs" not in kwargs
        assert "top_logprobs" not in kwargs
        assert model._parameter_adjustments == set()

    def test_logprobs_unsupported_message_is_persisted(
        self, model_config: ModelConfig, dataset_config: DatasetConfig
    ) -> None:
        """An explicit unsupported-logprobs message is persisted across datasets.

        Args:
            model_config:
                The model configuration fixture.
            dataset_config:
                The dataset configuration fixture.
        """
        model = object.__new__(LiteLLMModel)
        model.model_config = dataclasses.replace(model_config, model_id="openai/gpt-4o")
        model.dataset_config = dataset_config
        model.buffer = {"first_label_token_mapping": True}
        model._parameter_adjustments = set()
        model._max_thinking_budget = None

        model._handle_exception(
            error=Exception("logprobs is not supported"), logprobs=True
        )

        assert model._parameter_adjustments == {ParameterAdjustment.NO_LOGPROBS}

    @pytest.mark.parametrize(
        ("error_message", "response_type", "expected_response_type"),
        [
            ("Property keys should match pattern", "json_schema", "json_object"),
            ("'maxitems' is not supported", "json_object", None),
            ("must contain the word 'json'", "json_object", None),
        ],
        ids=["malformed-schema", "maxitems", "missing-json"],
    )
    def test_request_local_parameter_errors_are_not_persisted(
        self,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        error_message: str,
        response_type: str,
        expected_response_type: str | None,
    ) -> None:
        """Equivalent request-local errors do not persist adjustments.

        Args:
            model_config:
                The model configuration fixture.
            dataset_config:
                The dataset configuration fixture.
            error_message:
                Provider error message to handle.
            response_type:
                Response-format type supplied with the request.
            expected_response_type:
                Expected response-format type, or None when the format is removed.
        """
        model = object.__new__(LiteLLMModel)
        model.model_config = dataclasses.replace(model_config, model_id="openai/gpt-4o")
        model.dataset_config = dataset_config
        model.buffer = {"first_label_token_mapping": True}
        model._parameter_adjustments = set()
        model._max_thinking_budget = None

        result = model._handle_parameter_error(
            error=Exception(error_message),
            error_msg=error_message.lower(),
            model_id="test-model",
            generation_kwargs={"response_format": {"type": response_type}},
        )

        assert result is not None
        kwargs, wait_time, adjustment = result
        assert wait_time == 0
        assert adjustment is None
        if expected_response_type is None:
            assert "response_format" not in kwargs
        else:
            assert kwargs["response_format"] == {"type": expected_response_type}
        assert model._parameter_adjustments == set()

    @pytest.mark.parametrize(
        ("error_message", "response_type", "expected_adjustment", "keeps_format"),
        [
            (
                "'json_schema' is not supported",
                "json_schema",
                ParameterAdjustment.NO_JSON_SCHEMA,
                True,
            ),
            (
                "got an unexpected keyword argument 'response_format'",
                "json_object",
                ParameterAdjustment.NO_RESPONSE_FORMAT,
                False,
            ),
        ],
        ids=["json-schema", "response-format"],
    )
    def test_supported_parameter_errors_are_persisted(
        self,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        error_message: str,
        response_type: str,
        expected_adjustment: ParameterAdjustment,
        keeps_format: bool,
    ) -> None:
        """Equivalent response-format errors persist their adjustment.

        Args:
            model_config:
                The model configuration fixture.
            dataset_config:
                The dataset configuration fixture.
            error_message:
                Provider error message to handle.
            response_type:
                Response-format type supplied with the request.
            expected_adjustment:
                Expected persisted parameter adjustment.
            keeps_format:
                Whether the fallback retains a response format.
        """
        model = object.__new__(LiteLLMModel)
        model.model_config = dataclasses.replace(model_config, model_id="openai/gpt-4o")
        model.dataset_config = dataset_config
        model.buffer = {"first_label_token_mapping": True}
        model._parameter_adjustments = set()
        model._max_thinking_budget = None

        result = model._handle_parameter_error(
            error=Exception(error_message),
            error_msg=error_message.lower(),
            model_id="test-model",
            generation_kwargs={"response_format": {"type": response_type}},
        )

        assert result is not None
        kwargs, wait_time, adjustment = result
        assert wait_time == 0
        assert adjustment == expected_adjustment
        if keeps_format:
            assert kwargs["response_format"] == {"type": "json_object"}
        else:
            assert "response_format" not in kwargs


@pytest.mark.parametrize("env", [{}, {"ATLASCLOUD_API_KEY": "  "}])
def test_atlascloud_requires_api_key(
    env: dict[str, str], benchmark_config: BenchmarkConfig
) -> None:
    """A missing or empty Atlas Cloud key is rejected before any request.

    Args:
        env:
            The environment overrides to apply.
        benchmark_config:
            The benchmark configuration fixture.
    """
    with (
        patch.dict("os.environ", {"OPENAI_API_KEY": "unrelated"}, clear=True),
        patch.dict("os.environ", env),
        patch.object(litellm, "completion") as completion,
    ):
        result = LiteLLMModel.model_exists(
            model_id="atlascloud/deepseek-ai/deepseek-v4.1-flash",
            benchmark_config=benchmark_config,
        )
    assert isinstance(result, NeedsEnvironmentVariable)
    completion.assert_not_called()


def test_atlascloud_settings_do_not_touch_shared_config(
    benchmark_config: BenchmarkConfig,
) -> None:
    """Atlas Cloud settings stay on the model, not on the shared config.

    Args:
        benchmark_config:
            The benchmark configuration fixture.
    """
    benchmark_config = dataclasses.replace(
        benchmark_config, api_key="hf-token", api_base=None
    )
    model_id = "atlascloud/deepseek-ai/deepseek-v4.1-flash"
    with (
        patch.dict("os.environ", {"ATLASCLOUD_API_KEY": "atlas-key"}),
        patch.object(litellm, "completion") as completion,
    ):
        assert LiteLLMModel.model_exists(
            model_id=model_id, benchmark_config=benchmark_config
        )
    assert benchmark_config.api_key == "hf-token"
    assert benchmark_config.api_base is None
    assert completion.call_args.kwargs["api_key"] == "atlas-key"
    assert completion.call_args.kwargs["api_base"] == "https://api.atlascloud.ai/v1"
    assert completion.call_args.kwargs["model"] == (
        "openai/deepseek-ai/deepseek-v4.1-flash"
    )


def test_base_generate_accepts_text_completion_responses(
    model_config: ModelConfig,
    dataset_config: DatasetConfig,
    benchmark_config: BenchmarkConfig,
) -> None:
    """Base generation returns text from a real LiteLLM text completion.

    Args:
        model_config:
            The model configuration fixture.
        dataset_config:
            The dataset configuration fixture.
        benchmark_config:
            The benchmark configuration fixture.
    """
    model = LiteLLMModel(
        model_config=dataclasses.replace(model_config, model_id="openai/gpt-4o"),
        dataset_config=dataset_config,
        benchmark_config=dataclasses.replace(
            benchmark_config, generative_type=GenerativeType.BASE
        ),
        log_metadata=False,
        stop=["<end>"],
    )

    async def fake_text_completion(**kwargs: object) -> TextCompletionResponse:
        """Return a real text-completion response for generation.

        Args:
            kwargs:
                The arguments supplied to the completion request.

        Returns:
            A text-completion response.
        """
        return TextCompletionResponse(choices=[TextChoices(text="generated text")])

    with patch(
        target="euroeval.benchmark_modules.litellm.Router.atext_completion",
        new=AsyncMock(side_effect=fake_text_completion),
    ) as mock_text_completion:
        output = model.generate(inputs={"text": ["prompt"]})

    assert output.sequences == ["generated text"]
    assert mock_text_completion.call_args.kwargs["stop"] == ["<end>"]


def test_base_generation_kwargs_use_text_completion_stop_tokens(
    model_config: ModelConfig,
    dataset_config: DatasetConfig,
    benchmark_config: BenchmarkConfig,
) -> None:
    """Base generation probes accept real LiteLLM text-completion responses.

    Args:
        model_config:
            The model configuration fixture.
        dataset_config:
            The dataset configuration fixture.
        benchmark_config:
            The benchmark configuration fixture.
    """
    model = LiteLLMModel(
        model_config=dataclasses.replace(model_config, model_id="openai/gpt-4o"),
        dataset_config=dataset_config,
        benchmark_config=dataclasses.replace(
            benchmark_config, generative_type=GenerativeType.BASE
        ),
        log_metadata=False,
    )

    async def fake_text_completion(**kwargs: object) -> TextCompletionResponse:
        """Return a real text-completion response for the probe.

        Args:
            kwargs:
                The arguments supplied to the completion request.

        Returns:
            A text-completion response.
        """
        return TextCompletionResponse(choices=[TextChoices(text="Test response")])

    with patch(
        target="euroeval.benchmark_modules.litellm.Router.atext_completion",
        new=AsyncMock(side_effect=fake_text_completion),
    ) as mock_text_completion:
        generation_kwargs = model.get_generation_kwargs(dataset_config=dataset_config)

    assert generation_kwargs["stop"] == ["\n\n"]
    assert mock_text_completion.call_args.kwargs["stop"] == ["\n\n"]


@pytest.mark.parametrize(
    ("model_id", "api_base", "expected_model", "expected_base"),
    [
        (
            "bedrock/global.openai.gpt-5.5",
            None,
            "bedrock/converse/global.openai.gpt-5.5",
            None,
        ),
        ("bedrock/us.xai.grok-4.7", None, "bedrock/converse/us.xai.grok-4.7", None),
        (
            "bedrock_mantle/openai.gpt-6.2-sol",
            None,
            "bedrock_mantle/openai.gpt-6.2-sol",
            "https://bedrock-mantle.eu-west-1.api.aws/openai/v1",
        ),
        (
            "bedrock_mantle/xai.grok-4.3",
            None,
            "bedrock_mantle/xai.grok-4.3",
            "https://bedrock-mantle.eu-west-1.api.aws/openai/v1",
        ),
        (
            "bedrock_mantle/openai.gpt-6.2-sol",
            "https://custom.example.com/openai/v1",
            "bedrock_mantle/openai.gpt-6.2-sol",
            "https://custom.example.com/openai/v1",
        ),
    ],
)
def test_bedrock_discovery_uses_supported_transport(
    model_id: str,
    api_base: str | None,
    expected_model: str,
    expected_base: str | None,
    benchmark_config: BenchmarkConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Discovery selects a supported transport without registry metadata.

    Args:
        model_id:
            Published model or inference profile identifier.
        api_base:
            Optional endpoint override.
        expected_model:
            Expected outbound LiteLLM routing identifier.
        expected_base:
            Expected outbound endpoint.
        benchmark_config:
            Benchmark configuration fixture.
        monkeypatch:
            Environment isolation fixture.
    """
    monkeypatch.delenv("BEDROCK_MANTLE_REGION", raising=False)
    monkeypatch.delenv("BEDROCK_MANTLE_API_BASE", raising=False)
    monkeypatch.setenv("AWS_REGION_NAME", "eu-west-1")
    benchmark_config = dataclasses.replace(benchmark_config, api_base=api_base)
    with (
        patch("euroeval.benchmark_modules.litellm.litellm.model_list", []),
        patch("euroeval.benchmark_modules.litellm.litellm.completion") as completion,
    ):
        assert (
            LiteLLMModel.model_exists(
                model_id=model_id, benchmark_config=benchmark_config
            )
            is True
        )
    assert completion.call_args.kwargs["model"] == expected_model
    assert completion.call_args.kwargs["api_base"] == expected_base


@pytest.mark.parametrize(
    ("model_id", "context_length", "release_date"),
    [
        ("bedrock/global.openai.gpt-6.2-astra", 1_050_000, "2026-11-17"),
        ("bedrock/us.openai.gpt-6.2-sol", 1_050_000, "2026-11-17"),
        ("bedrock/global.openai.gpt-6-astra", 1_050_000, "2026-09-03"),
        ("bedrock/global.openai.gpt-6-sol", 1_050_000, "2026-09-22"),
        ("bedrock/global.openai.gpt-6-luna", 1_050_000, "2026-09-22"),
        ("bedrock/global.openai.gpt-6.1-sol", 1_000_000, "2026-09-29"),
        ("bedrock_mantle/openai.gpt-6.1-terra", 1_050_000, "2026-10-26"),
        ("bedrock/global.openai.gpt-5.6-sol", 1_050_000, "2026-07-09"),
        ("bedrock/in.openai.gpt-5.6-terra", 1_050_000, "2026-07-09"),
        ("bedrock/us-gov.openai.gpt-5.6-luna", 1_050_000, "2026-07-09"),
        ("bedrock/global.openai.gpt-5.5", 1_050_000, "2026-04-23"),
        ("bedrock/global.openai.gpt-5.4", 1_050_000, "2026-03-05"),
        ("bedrock/openai.gpt-oss-120b-1:0", 131_072, "2025-08-05"),
        ("bedrock/openai.gpt-oss-20b-1:0", 131_072, "2025-08-05"),
        ("bedrock_mantle/openai.gpt-oss-120b", 131_072, "2025-08-05"),
        ("bedrock_mantle/openai.gpt-oss-20b", 131_072, "2025-08-05"),
        ("bedrock/openai.gpt-oss-safeguard-120b", 131_072, "2025-10-29"),
        ("bedrock_mantle/openai.gpt-oss-safeguard-20b", 131_072, "2025-10-29"),
        ("bedrock/global.openai.gpt-5.6-cyber", 1_050_000, "2026-08-12"),
        ("bedrock/global.openai.gpt-daybreak-blue-5.6-sol", 1_050_000, "2026-08-12"),
        ("bedrock/global.openai.gpt-6-cyber", 1_050_000, "2026-12-01"),
        ("bedrock/global.openai.gpt-daybreak-blue-6-sol", 1_050_000, "2026-12-01"),
        ("bedrock/global.openai.gpt-daybreak-blue-6-luna", 1_050_000, "2026-12-01"),
        ("bedrock_mantle/xai.grok-4.3", 1_000_000, "2026-06-15"),
        ("bedrock/us.xai.grok-4.6", 500_000, "2026-08-12"),
        ("bedrock/global.xai.grok-4.7", 524_288, "2026-09-17"),
    ],
)
def test_bedrock_openai_and_grok_metadata(
    model_id: str,
    context_length: int,
    release_date: str,
    dataset_config: DatasetConfig,
    benchmark_config: BenchmarkConfig,
) -> None:
    """Catalog identifiers expose metadata and retain provider routing.

    Args:
        model_id:
            Published model or inference profile identifier.
        context_length:
            Documented context limit for this deployment.
        release_date:
            Known model release date.
        dataset_config:
            Dataset configuration fixture.
        benchmark_config:
            Benchmark configuration fixture.
    """
    benchmark_config = dataclasses.replace(
        benchmark_config,
        max_context_length=None,
        generative_type=None,
        api_base="https://example.invalid/v1",
    )
    config = LiteLLMModel.get_model_config(
        model_id=model_id, benchmark_config=benchmark_config
    )
    with patch(
        "euroeval.benchmark_modules.litellm.supports_reasoning", return_value=False
    ):
        model = LiteLLMModel(
            model_config=config,
            dataset_config=dataset_config,
            benchmark_config=benchmark_config,
            log_metadata=False,
        )
        assert model.generative_type == GenerativeType.REASONING
    assert config.model_id == model_id
    assert config.release_date == release_date
    assert model.model_max_length == context_length
    expected_transport_id = (
        "bedrock/converse/" + model_id.removeprefix("bedrock/")
        if model_id.startswith("bedrock/")
        else model_id
    )
    assert (
        clean_model_id(model_id=model_id, benchmark_config=benchmark_config)
        == expected_transport_id
    )


@pytest.mark.parametrize("api_base", [None, "https://bedrock.example.com"])
@pytest.mark.parametrize(
    "model_id",
    [
        "bedrock/anthropic.claude-opus-5-5",
        "bedrock/global.anthropic.claude-fable-5-2",
        "bedrock/eu.anthropic.claude-sonnet-5-5",
        "bedrock/jp.anthropic.claude-haiku-5-5",
    ],
)
def test_bedrock_transport_id_is_preserved(
    model_id: str, api_base: str | None, benchmark_config: BenchmarkConfig
) -> None:
    """Native Bedrock routing survives custom endpoint configuration.

    Args:
        model_id:
            Native Bedrock model or inference profile identifier.
        api_base:
            Optional custom endpoint.
        benchmark_config:
            Benchmark configuration fixture.
    """
    benchmark_config = dataclasses.replace(benchmark_config, api_base=api_base)
    assert (
        clean_model_id(model_id=model_id, benchmark_config=benchmark_config) == model_id
    )


@pytest.mark.parametrize(
    "generative_type", [GenerativeType.INSTRUCTION_TUNED, GenerativeType.REASONING]
)
def test_chat_generation_kwargs_keep_empty_stop_tokens(
    model_config: ModelConfig,
    dataset_config: DatasetConfig,
    benchmark_config: BenchmarkConfig,
    generative_type: GenerativeType,
) -> None:
    """Chat generation keeps its existing empty-stop default.

    Args:
        model_config:
            The model configuration fixture.
        dataset_config:
            The dataset configuration fixture.
        benchmark_config:
            The benchmark configuration fixture.
        generative_type:
            The chat generative type being tested.
    """
    model = LiteLLMModel(
        model_config=dataclasses.replace(model_config, model_id="openai/gpt-4o"),
        dataset_config=dataset_config,
        benchmark_config=dataclasses.replace(
            benchmark_config, generative_type=generative_type
        ),
        log_metadata=False,
    )

    async def fake_chat_completion(**kwargs: object) -> ModelResponse:
        """Return a real chat-completion response for the probe.

        Args:
            kwargs:
                The arguments supplied to the completion request.

        Returns:
            A chat-completion response.
        """
        return ModelResponse(choices=[Choices(message={"content": "Test response"})])

    with patch(
        target="euroeval.benchmark_modules.litellm.Router.acompletion",
        new=AsyncMock(side_effect=fake_chat_completion),
    ):
        generation_kwargs = model.get_generation_kwargs(dataset_config=dataset_config)

    assert generation_kwargs["stop"] == []


@pytest.mark.parametrize(
    ("name", "release_date"),
    [
        ("opus-5-5", "2026-09-22"),
        ("opus-5-6", "2026-12-21"),
        ("sonnet-5-5", "2026-09-28"),
        ("haiku-5-5", "2026-10-07"),
        ("fable-5-2", "2026-11-09"),
    ],
)
@pytest.mark.parametrize(
    "prefix",
    [
        "",
        "anthropic/",
        "bedrock/anthropic.",
        "bedrock/global.anthropic.",
        "bedrock/us.anthropic.",
    ],
)
def test_current_claude_metadata(
    name: str,
    release_date: str,
    prefix: str,
    dataset_config: DatasetConfig,
    benchmark_config: BenchmarkConfig,
) -> None:
    """Direct and Bedrock Claude IDs expose metadata without losing routing.

    Args:
        name:
            Published model name suffix.
        release_date:
            Documented launch date.
        prefix:
            Provider and inference routing prefix.
        dataset_config:
            Dataset configuration fixture.
        benchmark_config:
            Benchmark configuration fixture.
    """
    model_id = f"{prefix}claude-{name}"
    benchmark_config = dataclasses.replace(
        benchmark_config, max_context_length=None, generative_type=None
    )
    config = LiteLLMModel.get_model_config(
        model_id=model_id, benchmark_config=benchmark_config
    )
    with patch(
        "euroeval.benchmark_modules.litellm.supports_reasoning", return_value=False
    ):
        model = LiteLLMModel(
            model_config=config,
            dataset_config=dataset_config,
            benchmark_config=benchmark_config,
            log_metadata=False,
        )
        assert model.generative_type == GenerativeType.REASONING
    assert config.model_id == model_id
    assert config.release_date == release_date
    assert model.model_max_length == 1_000_000


@pytest.mark.parametrize(
    "model_id, expected",
    [
        (
            "atlascloud/deepseek-ai/deepseek-v4.1-flash",
            "openai/deepseek-ai/deepseek-v4.1-flash",
        ),
        ("atlascloud/deepseek/deepseek-chat", "openai/deepseek/deepseek-chat"),
        ("alx/deepseek/deepseek-chat", "openai/deepseek/deepseek-chat"),
        ("ordbogen/deepseek/deepseek-chat", "openai/deepseek/deepseek-chat"),
    ],
)
def test_gateway_prefix_selects_openai_transport(
    model_id: str, expected: str, benchmark_config: BenchmarkConfig
) -> None:
    """Gateway prefixes always select the OpenAI-compatible transport.

    Args:
        model_id:
            The gateway model ID.
        expected:
            The expected LiteLLM transport ID.
        benchmark_config:
            The benchmark configuration fixture.
    """
    benchmark_config = dataclasses.replace(benchmark_config, api_base=None)
    with patch.dict("os.environ", {"ALX_API_KEY": "k", "ORDBOGEN_API_KEY": "k"}):
        set_up_benchmark_config_for_model(
            model_id=model_id, benchmark_config=benchmark_config
        )
    assert (
        clean_model_id(model_id=model_id, benchmark_config=benchmark_config) == expected
    )


@pytest.mark.parametrize(
    ("name", "prefix", "release_date", "context_length"),
    [
        ("gpt-4o", "openai.", "2024-05-13", 128_000),
        ("claude-sonnet-4-6", "anthropic.", "2026-02-17", 1_000_000),
        ("grok-3-mini", "xai.", "2025-04-09", -1),
    ],
)
@pytest.mark.parametrize("route", ["bedrock/", "bedrock_mantle/"])
def test_shared_provider_prefix_metadata(
    name: str,
    prefix: str,
    release_date: str,
    context_length: int,
    route: str,
    dataset_config: DatasetConfig,
    benchmark_config: BenchmarkConfig,
) -> None:
    """All three providers share metadata across direct and AWS naming schemes.

    Args:
        name:
            Model name within the provider.
        prefix:
            AWS vendor prefix.
        release_date:
            Expected original release date.
        context_length:
            Expected context length, or unknown sentinel.
        route:
            LiteLLM AWS provider route.
        dataset_config:
            Dataset configuration fixture.
        benchmark_config:
            Benchmark configuration fixture.
    """
    model_id = f"{route}{prefix}{name}"
    benchmark_config = dataclasses.replace(benchmark_config, max_context_length=None)
    config = LiteLLMModel.get_model_config(
        model_id=model_id, benchmark_config=benchmark_config
    )
    model = LiteLLMModel(
        model_config=config,
        dataset_config=dataset_config,
        benchmark_config=benchmark_config,
        log_metadata=False,
    )
    assert config.model_id == model_id
    assert config.release_date == release_date
    assert model.model_max_length == context_length


@pytest.mark.parametrize(
    "model_id",
    [
        "bedrock/global.anthropic.claude-opus-5-50",
        "anthropic/claude-opus-5-6-preview",
        "bedrock/us.anthropic.claude-fable-5-2-preview",
        "anthropic/claude-haiku-5-5-preview",
    ],
)
def test_unknown_claude_variants_have_no_metadata(
    model_id: str, dataset_config: DatasetConfig, benchmark_config: BenchmarkConfig
) -> None:
    """Unpublished nearby model names do not inherit known metadata.

    Args:
        model_id:
            Unrecognised model identifier.
        dataset_config:
            Dataset configuration fixture.
        benchmark_config:
            Benchmark configuration fixture.
    """
    benchmark_config = dataclasses.replace(
        benchmark_config, max_context_length=None, generative_type=None
    )
    config = LiteLLMModel.get_model_config(
        model_id=model_id, benchmark_config=benchmark_config
    )
    model = LiteLLMModel(
        model_config=config,
        dataset_config=dataset_config,
        benchmark_config=benchmark_config,
        log_metadata=False,
    )
    assert config.release_date is None
    assert model.model_max_length == -1
