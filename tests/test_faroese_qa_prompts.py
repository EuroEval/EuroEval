"""Regression tests for Faroese question-answering prompts."""

import pytest

from euroeval.data_models import DatasetConfig, ModelConfig
from euroeval.dataset_configs.faroese import FOQA_CONFIG, MULTI_WIKI_QA_FO_CONFIG
from euroeval.enums import GenerativeType, InferenceBackend, ModelType
from euroeval.generation_utils import apply_prompt
from euroeval.languages import FAROESE


@pytest.mark.parametrize(
    "dataset_config",
    [FOQA_CONFIG, MULTI_WIKI_QA_FO_CONFIG],
    ids=["foqa", "multi-wiki-qa-fo"],
)
@pytest.mark.parametrize(
    "generative_type",
    [None, GenerativeType.INSTRUCTION_TUNED],
    ids=["base", "instruction"],
)
def test_faroese_qa_prompts_request_minimal_answer_spans(
    dataset_config: DatasetConfig, generative_type: GenerativeType | None
) -> None:
    """Both Faroese QA datasets request minimal answer spans in rendered prompts.

    Args:
        dataset_config: The Faroese question-answering dataset configuration.
        generative_type: The base or instruction-tuned prompting mode.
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
    context = "Bókin eitur Føroysk søga frá gomlum døgum."
    question = "Hvat eitur bókin?"
    answer = "Føroysk søga frá gomlum døgum"
    examples = {
        "context": [context],
        "question": [question],
        "answers": [{"text": [answer], "answer_start": [12]}],
    }
    few_shot_example = {
        "context": context,
        "question": question,
        "answers": {"text": [answer], "answer_start": [12]},
    }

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
        rendered["text"][0]
        if generative_type is None
        else rendered["messages"][0][-1]["content"]
    )
    assert "trimum orðum" not in prompt
    assert "bert við tí stytsta tekstbrotinum" in prompt
    assert context in prompt
    assert question in prompt
    if generative_type is None:
        assert f"Svara bert við tí stytsta tekstbrotinum: {answer}" in prompt
    else:
        assert any(
            message["role"] == "assistant" and message["content"] == answer
            for message in rendered["messages"][0]
        )
