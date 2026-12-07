"""Regression tests for Faroese question-answering prompts."""

import pytest

from euroeval.data_models import DatasetConfig, ModelConfig
from euroeval.dataset_configs.faroese import FOQA_CONFIG, MULTI_WIKI_QA_FO_CONFIG
from euroeval.enums import GenerativeType, InferenceBackend, ModelType
from euroeval.generation_utils import apply_prompt
from euroeval.languages import FAROESE


@pytest.mark.parametrize("dataset_config", [FOQA_CONFIG, MULTI_WIKI_QA_FO_CONFIG])
def test_faroese_qa_prompts_request_minimal_answer_spans(
    dataset_config: DatasetConfig,
) -> None:
    """Both Faroese QA datasets request minimal answer spans in rendered prompts.

    Args:
        dataset_config: The Faroese question-answering dataset configuration.
    """
    model_config = ModelConfig(
        model_id="test-model",
        revision="main",
        param=None,
        task="text-generation",
        languages=[FAROESE],
        inference_backend=InferenceBackend.LITELLM,
        merge=False,
        model_type=ModelType.GENERATIVE,
        fresh=False,
        model_cache_dir=".",
        adapter_base_model_id=None,
    )
    context = "Eirikur fann eina gamla bók í Tórshavn."
    question = "Hvat fann Eirikur?"
    answer = "eina gamla bók í Tórshavn"
    examples = {
        "context": [context],
        "question": [question],
        "answers": [{"text": [answer], "answer_start": [15]}],
    }
    few_shot_example = {
        "context": context,
        "question": question,
        "answers": {"text": [answer], "answer_start": [15]},
    }

    for generative_type in [None, GenerativeType.INSTRUCTION_TUNED]:
        rendered = apply_prompt(
            examples={key: list(value) for key, value in examples.items()},
            few_shot_examples=[few_shot_example],
            model_config=model_config,
            dataset_config=dataset_config,
            generative_type=generative_type,
            always_populate_text_field=False,
            tokeniser=None,
        )
        prompt = (
            rendered["prompt"][0]
            if generative_type is None
            else rendered["messages"][0][-1]["content"]
        )
        assert "bert við í mesta lagi trimum orðum" not in prompt
        assert "bert við tí stytsta tekstbrotinum" in prompt
        assert context in prompt
        assert question in prompt
        assert answer in prompt
