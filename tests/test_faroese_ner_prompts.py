"""Regression tests for Faroese NER prompt wording."""

from euroeval.data_models import ModelConfig
from euroeval.dataset_configs.faroese import FONE_CONFIG, WIKIANN_FO_CONFIG
from euroeval.enums import GenerativeType, InferenceBackend, ModelType
from euroeval.generation_utils import apply_prompt
from euroeval.languages import FAROESE


def test_faroese_instruction_prompt_renders_native_ner_instructions() -> None:
    """Faroese NER prompts render the required wording and structured labels."""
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
        "ner_tags": [["b-loc", "o", "o", "b-loc"]],
    }

    for dataset_config in (FONE_CONFIG, WIKIANN_FO_CONFIG):
        rendered = apply_prompt(
            examples={key: list(value) for key, value in examples.items()},
            few_shot_examples=[],
            model_config=model_config,
            dataset_config=dataset_config,
            generative_type=GenerativeType.INSTRUCTION_TUNED,
            always_populate_text_field=False,
            tokeniser=None,
        )
        prompt = rendered["prompt"][0]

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
        assert "Tórshavn" in str(rendered)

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
        assert "Klaksvík" in str(base_rendered)
