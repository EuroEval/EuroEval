"""Regression tests for concise reading-comprehension prompts."""

import pytest

from euroeval.data_models import DatasetConfig, ModelConfig
from euroeval.enums import GenerativeType, InferenceBackend, ModelType
from euroeval.generation_utils import apply_prompt
from euroeval.languages import Language
from euroeval.prompt_templates.reading_comprehension import RC_TEMPLATES
from euroeval.tasks import RC


@pytest.mark.parametrize("language", RC_TEMPLATES, ids=lambda language: language.code)
@pytest.mark.parametrize("few_shot", [False, True], ids=["zero-shot", "few-shot"])
@pytest.mark.parametrize(
    "generative_type",
    [None, GenerativeType.INSTRUCTION_TUNED],
    ids=["base", "instruction"],
)
def test_reading_comprehension_prompts_allow_concise_answers(
    language: Language, few_shot: bool, generative_type: GenerativeType | None
) -> None:
    """Render answer-only prompts with minimal words and complete demonstrations.

    Args:
        language: The reading-comprehension prompt language.
        few_shot: Whether to include a demonstration answer.
        generative_type: The base or instruction-tuned prompting mode.
    """
    dataset_config = DatasetConfig(
        name="prompt-test",
        pretty_name="Prompt test",
        source="prompt-test",
        task=RC,
        languages=[language],
    )
    model_config = ModelConfig(
        model_id="test-model",
        revision="main",
        param=None,
        task="text-generation",
        languages=[language],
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
        few_shot_examples=[few_shot_example] if few_shot else [],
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
    expected_guidance = {
        "sq": ("me sa më pak fjalë", "vetëm përgjigjja"),
        "be": ("як мага меншай колькасцю слоў", "толькі адказ"),
        "bs": ("sa što manje riječi", "samo odgovor"),
        "bg": ("възможно най-малко думи", "само отговорът"),
        "ca": ("amb tan poques paraules com sigui possible", "només la resposta"),
        "hr": ("što manje riječi", "samo odgovor"),
        "cs": ("co nejméně slovy", "pouze odpověď"),
        "da": ("med så få ord som muligt", "kun svaret"),
        "de": ("in so wenigen Wörtern wie möglich", "nur die Antwort"),
        "el": ("με όσο το δυνατόν λιγότερες λέξεις", "μόνο την απάντηση"),
        "hu": ("a lehető legkevesebb szóval", "csak a választ"),
        "en": ("in as few words as possible", "answer only"),
        "es": ("en el menor número de palabras posible", "solo la respuesta"),
        "et": ("võimalikult väheste sõnadega", "ainult vastus"),
        "fi": ("mahdollisimman vähin sanoin", "vain vastaus"),
        "fo": ("við so fáum orðum sum gjørligt", "bert svarið"),
        "fr": ("en aussi peu de mots que possible", "uniquement la réponse"),
        "is": ("með sem fæstum orðum", "aðeins svarið"),
        "it": ("con il minor numero di parole possibile", "solo la risposta"),
        "lt": ("kuo mažiau žodžių", "tik atsakymą"),
        "lv": ("ar pēc iespējas mazāk vārdiem", "tikai atbildi"),
        "nb": ("med så få ord som mulig", "kun svaret"),
        "nl": ("in zo weinig mogelijk woorden", "alleen het antwoord"),
        "nn": ("med så få ord som mogleg", "berre svaret"),
        "no": ("med så få ord som mulig", "kun svaret"),
        "ro": ("cu cât mai puține cuvinte posibil", "doar răspunsul"),
        "pl": ("jak najmniejszej liczby słów", "tylko odpowiedź"),
        "pt": ("com o menor número de palavras possível", "apenas a resposta"),
        "sl": ("s čim manj besedami", "samo odgovor"),
        "sk": ("čo najmenším počtom slov", "iba odpoveď"),
        "sr": ("са што мање речи", "само одговор"),
        "sv": ("med så få ord som möjligt", "endast svaret"),
        "uk": ("якомога меншою кількістю слів", "лише відповідь"),
        "lb": ("mat sou mann Wierder wéi méiglech", "nëmmen d'Äntwert"),
    }
    brevity, answer_only = expected_guidance[language.code]
    assert brevity in prompt
    assert answer_only in prompt
    assert "trimum orðum" not in prompt
    assert "3" not in prompt
    assert context in prompt
    assert question in prompt
    if not few_shot:
        return
    if generative_type is None:
        assert f": {answer}\n" in prompt
    else:
        assert any(
            message["role"] == "assistant" and message["content"] == answer
            for message in rendered["messages"][0]
        )
