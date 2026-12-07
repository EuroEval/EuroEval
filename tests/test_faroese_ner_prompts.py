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
        assert "Navngivnar eindir:" in prompt
        assert "Eyðmerk navngivnu eindirnar í setninginum." in prompt
        assert '„staður"' in prompt or '"staður"' in prompt
        assert "listar við navngivnu eindunum" in prompt
        assert "Tórshavn" in str(rendered)
