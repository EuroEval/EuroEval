"""Regression tests for Faroese NER prompt wording."""

import json

import pytest

from euroeval.data_models import DatasetConfig, ModelConfig
from euroeval.dataset_configs.faroese import FONE_CONFIG, WIKIANN_FO_CONFIG
from euroeval.enums import GenerativeType, InferenceBackend, ModelType
from euroeval.generation_utils import apply_prompt
from euroeval.languages import FAROESE


@pytest.mark.parametrize(
    "dataset_config", [FONE_CONFIG, WIKIANN_FO_CONFIG], ids=["fone", "wikiann-fo"]
)
def test_faroese_instruction_prompt_renders_native_ner_instructions(
    dataset_config: DatasetConfig,
) -> None:
    """Faroese NER prompts render the required wording and structured labels.

    Args:
        dataset_config:
            The Faroese named-entity-recognition dataset configuration.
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
    examples = {
        "tokens": [["Tórshavn", "er", "í", "Føroyum"]],
        "labels": [["b-loc", "o", "o", "b-loc"]],
    }

    rendered = apply_prompt(
        examples={key: list(value) for key, value in examples.items()},
        few_shot_examples=[],
        model_config=model_config,
        dataset_config=dataset_config,
        generative_type=GenerativeType.INSTRUCTION_TUNED,
        always_populate_text_field=False,
        tokeniser=None,
    )
    prompt = rendered["messages"][0][-1]["content"]

    assert "Setningur: Tórshavn er í Føroyum" in prompt
    assert (
        "Eyðmerk navngivnu eindirnar í setninginum. Tú skalt bera hetta aftur "
        "sum JSON-orðabók við lyklunum"
    ) in prompt
    assert "'staður'" in prompt
    assert "'felagsskapur'" in prompt
    assert "'persónur'" in prompt
    assert "'ymiskt'" in prompt
    assert (
        "Virðini skulu vera listar við navngivnu eindunum av tí slagnum í somu "
        "raðfylgju, sum tær koma fyri í setninginum."
    ) in prompt

    base_rendered = apply_prompt(
        examples={key: list(value) for key, value in examples.items()},
        few_shot_examples=[{"tokens": ["Klaksvík"], "labels": ["b-loc"]}],
        model_config=model_config,
        dataset_config=dataset_config,
        generative_type=None,
        always_populate_text_field=False,
        tokeniser=None,
    )
    base_prompt = base_rendered["prompt"][0]

    assert "Setningur: Tórshavn er í Føroyum\nNavngivnar eindir:" in base_prompt
    text = base_rendered["text"][0]
    assert text.startswith(
        "Her eru nakrir setningar og nakrar JSON-orðabøkur við navngivnum "
        "eindum, sum eru í setningunum."
    )
    example_line = next(
        line for line in text.splitlines() if line.startswith("Navngivnar eindir: {")
    )
    assert json.loads(example_line.removeprefix("Navngivnar eindir: ")) == {
        "persónur": [],
        "staður": ["Klaksvík"],
        "felagsskapur": [],
        "ymiskt": [],
    }
