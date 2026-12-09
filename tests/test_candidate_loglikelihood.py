"""CPU tests of native candidate scoring and its evaluation protocol."""

import collections.abc as c
import sys
import typing as t
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from datasets import Dataset, DatasetDict
from huggingface_hub import HfApi

import euroeval.benchmark_modules.vllm as vllm_module
from euroeval import Benchmarker
from euroeval.benchmark_modules.vllm import VLLMModel
from euroeval.data_models import BenchmarkConfig, DatasetConfig, ModelConfig
from euroeval.enums import GenerativeType, InferenceBackend, ModelType
from euroeval.exceptions import InvalidBenchmark, InvalidModel
from euroeval.generation import generate
from euroeval.generation_utils import apply_prompt
from euroeval.languages import DANISH
from euroeval.metrics.base import Metric
from euroeval.model_loading import load_model
from euroeval.task_group_utils.sequence_classification import compute_metrics
from euroeval.tasks import KNOW, NER, SENT

if t.TYPE_CHECKING:
    from vllm import SamplingParams


@pytest.fixture
def cll_dataset() -> DatasetConfig:
    """Return a dataset with mapped Unicode labels sharing token prefixes."""
    return DatasetConfig(
        name="candidate-test",
        task=replace(
            SENT,
            metrics=[PositionWeightedAccuracy(name="accuracy", pretty_name="Accuracy")],
        ),
        languages=[DANISH],
        labels=["Opý", "long", "other"],
        prompt_prefix="",
        prompt_template="{text}\nAnswer: {label}",
        prompt_label_mapping={"Opý": "Å", "long": "Åβ", "other": "Ø"},
    )


class PositionWeightedAccuracy(Metric):
    """Measure accuracy with positional weights, making row order observable."""

    def __call__(
        self,
        predictions: c.Sequence,
        references: c.Sequence,
        dataset: Dataset,
        dataset_config: DatasetConfig,
        benchmark_config: BenchmarkConfig,
    ) -> float:
        """Score matching labels with later rows carrying larger weights.

        Args:
            predictions: Predicted canonical label IDs.
            references: Gold canonical label IDs.
            dataset: Evaluated dataset.
            dataset_config: Dataset configuration.
            benchmark_config: Benchmark configuration.

        Returns:
            Position-weighted accuracy.
        """
        return sum(
            index
            for index, (pred, ref) in enumerate(
                zip(predictions, references, strict=True), 1
            )
            if pred == ref
        ) / sum(range(1, len(references) + 1))


class PromptLogprobEngine:
    """Return vLLM-shaped responses with sparse actual-token prompt logprobs."""

    def __init__(self) -> None:
        """Create an available engine with no recorded inference effects."""
        self.failure: str | None = None
        self.scored_prompts: list[list[int]] = []

    def generate(
        self, prompts: list[dict], sampling_params: "SamplingParams", **kwargs: object
    ) -> list[SimpleNamespace]:
        """Serve explicit token prompts with one irrelevant completion each.

        Args:
            prompts: Token prompts in request order.
            sampling_params: vLLM scoring request parameters.
            **kwargs: Optional engine settings unrelated to scoring.

        Returns:
            Prompt tokens, logprobs, and a throwaway generated token per request.

        Raises:
            ValueError: If the engine is unavailable or the request is not native.
        """
        if self.failure == "unavailable":
            raise ValueError("Engine is unavailable")
        if (
            sampling_params.prompt_logprobs != 1
            or sampling_params.max_tokens != 1
            or sampling_params.structured_outputs is not None
            or sampling_params.stop
            or sampling_params.temperature != 0
        ):
            raise ValueError("Expected an unconstrained native prompt logprob request")
        outputs = []
        for prompt in prompts:
            ids = prompt["prompt_token_ids"]
            if not isinstance(ids, list) or not ids or ids[0] != 1:
                raise ValueError("Expected explicit token IDs including BOS")
            self.scored_prompts.append(ids)
            logprobs = [None]
            for token_id in ids[1:]:
                value = -0.25 if token_id == ord("β") + 10 else -1.0
                if token_id == 5:
                    value = -0.5
                logprobs.append(
                    {
                        0: SimpleNamespace(logprob=-0.1),
                        token_id: SimpleNamespace(logprob=value),
                    }
                )
            outputs.append(
                SimpleNamespace(
                    prompt_token_ids=list(ids),
                    prompt_logprobs=logprobs,
                    outputs=[
                        SimpleNamespace(text="unrelated generation", token_ids=[0])
                    ],
                )
            )
        if self.failure == "count":
            return outputs[:-1]
        last = outputs[-1]
        if self.failure == "ids":
            last.prompt_token_ids[0] = 9
        elif self.failure == "length":
            last.prompt_logprobs.pop()
        elif self.failure == "missing":
            last.prompt_logprobs[-1].pop(last.prompt_token_ids[-1])
        elif self.failure == "none":
            last.prompt_logprobs[-1] = None
        elif self.failure == "nan":
            last.prompt_logprobs[-1][last.prompt_token_ids[-1]].logprob = float("nan")
        elif self.failure == "positive":
            last.prompt_logprobs[-1][last.prompt_token_ids[-1]].logprob = 0.1
        return outputs


@pytest.fixture
def engine() -> PromptLogprobEngine:
    """Return a native-engine adapter for the current test."""
    return PromptLogprobEngine()


@pytest.fixture
def native_model(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    engine: PromptLogprobEngine,
    cll_dataset: DatasetConfig,
    benchmark_config: BenchmarkConfig,
    model_config: ModelConfig,
) -> VLLMModel:
    """Construct the real module with fake model storage, tokenizer and engine.

    Args:
        monkeypatch: Fixture for replacing backend dependencies.
        tmp_path: Isolated model cache.
        engine: In-memory vLLM transport.
        cll_dataset: Classification dataset configuration.
        benchmark_config: Configuration to specialise to candidate scoring.
        model_config: Configuration to specialise to native vLLM.

    Returns:
        A model ready to submit token-level scoring requests.
    """
    pytest.importorskip("vllm")
    monkeypatch.setattr(
        vllm_module, "current_platform", SimpleNamespace(is_cpu=lambda: False)
    )
    monkeypatch.setattr(
        vllm_module,
        "load_hf_model_config",
        lambda **kwargs: SimpleNamespace(max_position_embeddings=96),
    )
    monkeypatch.setattr(
        vllm_module, "load_tokeniser", lambda **kwargs: GreedyTokenizer()
    )
    monkeypatch.setattr(vllm_module, "load_model", lambda **kwargs: engine)
    monkeypatch.setattr(
        vllm_module, "get_end_of_reasoning_token", lambda **kwargs: None
    )
    monkeypatch.setattr(vllm_module, "get_custom_stop_tokens", lambda **kwargs: [])
    return VLLMModel(
        model_config=replace(
            model_config,
            model_id="test/decoder",
            inference_backend=InferenceBackend.VLLM,
            model_type=ModelType.GENERATIVE,
            fresh=False,
            model_cache_dir=str(tmp_path),
        ),
        dataset_config=cll_dataset,
        benchmark_config=replace(
            benchmark_config,
            generative_type=GenerativeType.BASE,
            use_candidate_loglikelihood=True,
        ),
        log_metadata=False,
    )


class GreedyTokenizer:
    """Use a BOS and greedy joined pieces spanning spaces or punctuation."""

    model_max_length = 96
    bos_token = "<bos>"

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        """Tokenise text with a small greedy vocabulary and Unicode fallback.

        Args:
            text: Context or complete context-plus-continuation.
            add_special_tokens: Whether to prepend the BOS ID.

        Returns:
            Token IDs, preserving the prefix where it ends on a token boundary.
        """
        tokens = [1] if add_special_tokens else []
        while text:
            for piece, token_id in ((":Å", 2), (" Å", 3), (" Ø", 4), (" Ž", 5)):
                if text.startswith(piece):
                    tokens.append(token_id)
                    text = text[len(piece) :]
                    break
            else:
                tokens.append(ord(text[0]) + 10)
                text = text[1:]
        return tokens


def test_cache_reuses_only_exact_ordered_candidates_and_keeps_all_rows(
    native_model: VLLMModel,
    engine: PromptLogprobEngine,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Persist scores; distinguish changed order, mapping and canonical labels.

    Args:
        native_model: Real candidate-scoring module.
        engine: In-memory vLLM transport.
        tmp_path: Directory for research outputs.
        monkeypatch: Fixture for choosing the normal cache filename in this test.
    """
    monkeypatch.delattr(sys, "_called_from_test")
    monkeypatch.chdir(tmp_path)
    config = replace(native_model.benchmark_config, debug=True)
    base = {
        "text": "Answer: ",
        "candidate_labels": ["Opý", "other"],
        "candidate_continuations": ["Å", "Ø"],
        "label": "Opý",
    }
    reordered = {
        **base,
        "candidate_labels": ["other", "Opý"],
        "candidate_continuations": ["Ø", "Å"],
        "label": "other",
    }
    remapped = {**base, "candidate_continuations": ["Å", "Ž"], "label": "other"}
    renamed = {**base, "candidate_labels": ["long", "other"], "label": "long"}

    def evaluate(rows: list[dict]) -> float:
        """Evaluate the supplied rows through the public generation pipeline.

        Args:
            rows: Prepared classifications in their original order.

        Returns:
            Position-weighted accuracy of the cohort.
        """
        scores = generate(
            model=native_model,
            datasets=[DatasetDict({"test": Dataset.from_list(rows)})],
            model_config=native_model.model_config,
            dataset_config=native_model.dataset_config,
            benchmark_config=config,
        )
        return t.cast(float, scores[0]["accuracy"])

    assert evaluate([base]) == 1.0
    assert list(tmp_path.glob("*-cll-model-outputs.json"))
    mixed = [base, reordered, {**base, "label": "other"}, remapped, renamed]
    assert evaluate(mixed) == 12 / 15
    assert len(engine.scored_prompts) == 8
    engine.failure = "unavailable"
    assert evaluate(mixed) == 12 / 15


@pytest.mark.parametrize(
    ("labels", "expected"), [([], ["a", "b"]), (["A", "B"], ["A", "B"])]
)
def test_candidate_mcq_metrics_match_dynamic_or_canonical_labels(
    benchmark_config: BenchmarkConfig,
    model_config: ModelConfig,
    labels: list[str],
    expected: list[str],
) -> None:
    """Fold dynamic labels for scoring without changing canonical identities."""
    config = DatasetConfig(
        name="candidate-mcq",
        task=replace(
            KNOW,
            metrics=[PositionWeightedAccuracy(name="accuracy", pretty_name="Accuracy")],
        ),
        languages=[DANISH],
        labels=labels,
    )
    examples = {"text": ["Question?\nA. First\nB. Second"], "label": ["A"]}
    output = apply_prompt(
        examples=examples.copy(),
        few_shot_examples=[],
        model_config=model_config,
        dataset_config=config,
        generative_type=GenerativeType.BASE,
        always_populate_text_field=True,
        tokeniser=None,
        use_candidate_loglikelihood=True,
    )
    (candidates,) = output["candidate_labels"]
    assert candidates == expected
    scores = compute_metrics(
        model_outputs_and_labels=([candidates[0]], examples["label"]),
        dataset_config=config,
        benchmark_config=replace(benchmark_config, use_candidate_loglikelihood=True),
        dataset=Dataset.from_dict(examples),
    )
    assert scores["accuracy"] == 1.0


@pytest.mark.parametrize(
    "text",
    ["Question?\nChoices:\na. First\nA. Second", "Question?\na. First\nc. Third"],
)
def test_candidate_prompt_rejects_ambiguous_answer_options(
    model_config: ModelConfig, text: str
) -> None:
    """Reject an ambiguous option block instead of guessing its candidates."""
    with pytest.raises(InvalidBenchmark):
        apply_prompt(
            examples={"text": [text], "label": ["a"]},
            few_shot_examples=[],
            model_config=model_config,
            dataset_config=DatasetConfig(name="mcq", task=KNOW, languages=[DANISH]),
            generative_type=GenerativeType.BASE,
            always_populate_text_field=True,
            tokeniser=None,
            use_candidate_loglikelihood=True,
        )


def test_candidate_prompt_rejects_nonterminal_label_slot(
    cll_dataset: DatasetConfig, model_config: ModelConfig
) -> None:
    """Do not prepare a scoring context that puts the answer beyond its slot."""
    cll_dataset.prompt_template = "{text}\nAnswer: [{label}]"
    with pytest.raises(InvalidBenchmark, match=r"\{label\}"):
        apply_prompt(
            examples={"text": ["Question"], "label": ["Opý"]},
            few_shot_examples=[{"text": "Demo", "label": "Opý"}],
            model_config=model_config,
            dataset_config=cll_dataset,
            generative_type=GenerativeType.BASE,
            always_populate_text_field=True,
            tokeniser=None,
            use_candidate_loglikelihood=True,
        )


def test_config_rejects_incompatible_scoring_modes(
    cll_dataset: DatasetConfig,
    benchmark_config: BenchmarkConfig,
    model_config: ModelConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject BPC, non-base decoders, non-classification and non-native backends.

    Args:
        cll_dataset: Local classification dataset configuration.
        benchmark_config: Benchmark settings for the backend validation.
        model_config: Model settings for the backend validation.
        monkeypatch: Fixture for simulating no remote dataset matching the local config.
    """
    monkeypatch.setattr(HfApi, "repo_exists", lambda *args, **kwargs: False)
    assert (
        Benchmarker(dataset=cll_dataset).benchmark_config.use_candidate_loglikelihood
        is False
    )
    with pytest.raises(ValueError):
        Benchmarker(
            dataset=cll_dataset,
            use_candidate_loglikelihood=True,
            use_bits_per_character=True,
        )
    with pytest.raises(ValueError):
        Benchmarker(
            dataset=cll_dataset,
            use_candidate_loglikelihood=True,
            generative_type=GenerativeType.INSTRUCTION_TUNED,
        )
    with pytest.raises(ValueError):
        Benchmarker(
            dataset=cll_dataset,
            use_candidate_loglikelihood=True,
            api_base="http://localhost",
        )
    ner = DatasetConfig(name="ner-test", task=NER, languages=[DANISH])
    with pytest.raises(ValueError):
        Benchmarker(dataset=ner, use_candidate_loglikelihood=True)
    with pytest.raises(InvalidModel):
        load_model(
            model_config=replace(
                model_config,
                inference_backend=InferenceBackend.LITELLM,
                model_type=ModelType.GENERATIVE,
                fresh=False,
            ),
            dataset_config=cll_dataset,
            benchmark_config=replace(
                benchmark_config, use_candidate_loglikelihood=True
            ),
        )


def test_failed_iteration_cannot_return_partial_scores(native_model: VLLMModel) -> None:
    """Discard an entire evaluation if a later candidate iteration cannot score."""
    base = {
        "text": "Answer: ",
        "candidate_labels": ["Opý", "other"],
        "candidate_continuations": ["Å", "Ø"],
        "label": "Opý",
    }
    with pytest.raises(InvalidBenchmark):
        generate(
            model=native_model,
            datasets=[
                DatasetDict({"test": Dataset.from_list([row])})
                for row in (base, {**base, "text": "Answer:"})
            ],
            model_config=native_model.model_config,
            dataset_config=native_model.dataset_config,
            benchmark_config=native_model.benchmark_config,
        )


@pytest.mark.parametrize(
    "failure", ["count", "ids", "length", "missing", "none", "nan", "positive"]
)
def test_native_rejects_incomplete_or_invalid_continuation(
    native_model: VLLMModel, engine: PromptLogprobEngine, failure: str
) -> None:
    """Never return scores after a malformed token-level response.

    Args:
        native_model: Real candidate-scoring module.
        engine: In-memory vLLM transport.
        failure: Malformation to inject.
    """
    engine.failure = failure
    with pytest.raises(InvalidBenchmark):
        native_model.score_candidates(
            inputs={
                "text": ["Answer: "],
                "candidate_labels": [["Opý", "long"]],
                "candidate_continuations": [["Å", "Åβ"]],
            }
        )


@pytest.mark.parametrize(
    ("prompt", "continuations"),
    [
        ("Answer:", ["Å", "Ø"]),
        ("Q" * 96 + ": ", ["Å", "Ø"]),
        ("Answer: ", ["Å", "Å"]),
        ("Answer: ", ["", "Ø"]),
    ],
)
def test_native_rejects_invalid_prompts_before_inference(
    native_model: VLLMModel,
    engine: PromptLogprobEngine,
    prompt: str,
    continuations: list[str],
) -> None:
    """Reject unresolved boundary merges, overlength and ambiguous candidates.

    Args:
        native_model: Real candidate-scoring module.
        engine: In-memory vLLM transport.
        prompt: The context to validate.
        continuations: The continuations to validate.
    """
    with pytest.raises(InvalidBenchmark):
        native_model.score_candidates(
            inputs={
                "text": [prompt],
                "candidate_labels": [["Opý", "other"]],
                "candidate_continuations": [continuations],
            }
        )
    assert engine.scored_prompts == []


def test_native_scores_full_joint_continuations(native_model: VLLMModel) -> None:
    """Use raw sums, actual tokens and candidate-order ties without matching text."""
    output = native_model.score_candidates(
        inputs={
            "text": ["Answer: "],
            "candidate_labels": [["Opý", "long", "other"]],
            "candidate_continuations": [["Å", "Åβ", "Ø"]],
        }
    )
    assert output.candidate_scores == [{"Opý": -1.0, "long": -1.25, "other": -1.0}]
    assert output.predicted_labels == ["Opý"]
    assert output.sequences == ["Å"]


def test_plain_mcq_prompt_keeps_demonstrations_and_row_choices(
    model_config: ModelConfig,
) -> None:
    """Derive candidates from the current row, not its gold, prose or demonstrations."""
    config = DatasetConfig(
        name="candidate-mcq",
        task=KNOW,
        languages=[DANISH],
        labels=["a", "b", "c"],
        prompt_prefix="",
        prompt_template="{text}\nAnswer: {label}",
        prompt_label_mapping={"a": "Å", "b": "Ø", "c": "Ž"},
    )
    output = apply_prompt(
        examples={
            "text": [
                "Passage:\nc. Discuss this.\na. Or that.\nQuestion?\n"
                "Svarmuligheder:\na. First\nb. Second",
                "Other?\nChoices:\nc. Blue\nb. Green",
                "Passage:\nc. A passage label.\nQuestion?\na. One\nb. Two",
            ],
            "label": ["c", "a", "b"],
        },
        few_shot_examples=[{"text": "Demo?\nChoices:\na. 1\nb. 2\nc. 3", "label": "c"}],
        model_config=model_config,
        dataset_config=config,
        generative_type=GenerativeType.BASE,
        always_populate_text_field=True,
        tokeniser=None,
        classification_output_key="answer",
        use_candidate_loglikelihood=True,
    )
    assert output["candidate_labels"] == [["a", "b"], ["c", "b"], ["a", "b"]]
    assert output["candidate_continuations"] == [["Å", "Ø"], ["Ž", "Ø"], ["Å", "Ø"]]
    assert "c. 3\nAnswer: Ž" in output["text"][0]
    assert "a. First b. Second\nAnswer: " in output["text"][0]
    assert output["text"][0].endswith("Answer: ")
    assert '{"answer"' not in output["text"][0]
