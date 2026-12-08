"""Tests for the `token_hallucination_classifier` metrics module."""

import collections.abc as c
import typing as t
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from datasets import Dataset

from euroeval.enums import Device
from euroeval.exceptions import InvalidBenchmark
from euroeval.metrics.token_hallucination_classifier import (
    TokenHallucinationMetric,
    detect_hallucinations,
    hallucination_metric,
)

DETECTOR_PATH = "euroeval.metrics.token_hallucination_classifier.HallucinationDetector"
HF_API_PATH = "euroeval.metrics.token_hallucination_classifier.HfApi"


@pytest.fixture(autouse=True)
def _mock_hf_api() -> t.Generator[None, None, None]:
    """Patch ``HfApi`` so the hallucination model is always reported as existing.

    Yields:
        None.
    """
    with patch(HF_API_PATH) as mock_api:
        mock_api.return_value.repo_exists.return_value = True
        yield


class DummyDevice:
    """Dummy device for testing."""

    type = "cpu"


class DummyBenchmarkConfig:
    """Dummy benchmark config for testing."""

    device = DummyDevice()
    cache_dir = ".euroeval_cache"


@pytest.fixture
def benchmark_config() -> t.Generator[DummyBenchmarkConfig, None, None]:
    """Yield a dummy benchmark config.

    Yields:
        A DummyBenchmarkConfig instance.
    """
    yield DummyBenchmarkConfig()


class DummyLanguage:
    """Dummy language for testing."""

    code = "da"


class DummyDatasetConfig:
    """Dummy dataset config for testing."""

    main_language = DummyLanguage()


@pytest.fixture
def dataset_config() -> t.Generator[DummyDatasetConfig, None, None]:
    """Yield a dummy dataset config.

    Yields:
        A DummyDatasetConfig instance.
    """
    yield DummyDatasetConfig()


def test_all_empty_answers_raise_invalid_benchmark(
    metric: TokenHallucinationMetric,
    dataset_config: DummyDatasetConfig,
    benchmark_config: DummyBenchmarkConfig,
    make_dataset: t.Callable[[list[str]], Dataset],
) -> None:
    """Reject cohorts that contain no answer content tokens.

    Args:
        metric: Metric supplied to the test.
        dataset_config: Dataset configuration exercised by the test.
        benchmark_config: Benchmark configuration exercised by the test.
        make_dataset: Make dataset supplied to the test.
    """
    detector = _make_detector(
        predict_return=[{"token": "<eos>", "pred": 0, "prob": 0.1}]
    )
    with patch(DETECTOR_PATH, return_value=detector):
        with pytest.raises(InvalidBenchmark):
            metric(
                predictions=[
                    {"id": "0", "prediction_text": ""},
                    {"id": "1", "prediction_text": " "},
                ],
                references=[],
                dataset=make_dataset(["context"] * 2),
                dataset_config=dataset_config,  # ty: ignore[invalid-argument-type]
                benchmark_config=benchmark_config,  # ty: ignore[invalid-argument-type]
            )


def _make_detector(
    predict_return: list[dict[str, t.Any]] | None = None,
    predict_side_effect: c.Callable[..., list[dict[str, t.Any]]] | None = None,
    max_length: int = 512,
) -> MagicMock:
    """Build a mocked ``HallucinationDetector`` instance.

    Args:
        predict_return (optional):
            Value returned by ``predict_prompt`` for every call; defaults to ``None``
            when a side effect is configured.
        predict_side_effect (optional):
            Callable used as the ``predict_prompt`` side effect, taking precedence
            over ``predict_return``; defaults to ``None``.
        max_length (optional):
            The detector's maximum input sequence length. Defaults to ``512``.

    Returns:
        A configured mock detector instance.
    """
    detector = MagicMock()
    tokenizer = MagicMock()
    tokenizer.return_value = {"input_ids": [1, 2, 3]}
    tokenizer.all_special_tokens = ["<eos>", "<sep>"]
    detector.detector.tokenizer = tokenizer
    detector.detector.max_length = max_length
    if predict_side_effect is not None:
        detector.predict_prompt.side_effect = predict_side_effect
    else:
        detector.predict_prompt.return_value = predict_return
    return detector


@pytest.fixture
def make_dataset() -> t.Callable[[list[str]], Dataset]:
    """Return a factory that builds datasets from contexts.

    Returns:
        A function that creates datasets from lists of contexts.
    """

    def _make(contexts: list[str]) -> Dataset:
        """Make for this test.

        Args:
            contexts:
                Contexts supplied to the test.

        Returns:
            The value returned by the test helper.
        """
        return Dataset.from_list(
            [{"id": str(idx), "context": ctx} for idx, ctx in enumerate(contexts)]
        )

    return _make


@pytest.fixture
def metric() -> t.Generator[TokenHallucinationMetric, None, None]:
    """Yield a fresh TokenHallucinationMetric instance for each test.

    Yields:
        A new TokenHallucinationMetric instance.
    """
    yield TokenHallucinationMetric(
        name="hallucination_rate", pretty_name="Hallucination rate"
    )


def test_all_hallucinations_returns_one(
    metric: TokenHallucinationMetric,
    dataset_config: DummyDatasetConfig,
    benchmark_config: DummyBenchmarkConfig,
    make_dataset: t.Callable[[list[str]], Dataset],
) -> None:
    """Return 1.0 when every token is flagged as hallucinated.

    Args:
        metric:
            Metric supplied to the test.
        dataset_config:
            Dataset configuration exercised by the test.
        benchmark_config:
            Benchmark configuration exercised by the test.
        make_dataset:
            Make dataset supplied to the test.
    """
    detector = _make_detector(
        predict_return=[{"token": "claim", "pred": 1, "prob": 0.9}]
    )
    dataset = make_dataset(["ctx1", "ctx2"])
    predictions = [
        {"id": "0", "prediction_text": "hallucinated1", "no_answer_probability": 0.0},
        {"id": "1", "prediction_text": "hallucinated2", "no_answer_probability": 0.0},
    ]
    with patch(DETECTOR_PATH, return_value=detector):
        result = metric(
            predictions=predictions,
            references=[],
            dataset=dataset,
            dataset_config=dataset_config,  # ty: ignore[invalid-argument-type]
            benchmark_config=benchmark_config,  # ty: ignore[invalid-argument-type]
        )
    assert result == pytest.approx(1.0)


def test_content_weighting_excludes_refusal_and_eos_predictions(tmp_path: Path) -> None:
    """Weight counted content tokens and exclude EOS regardless of prediction."""
    detector = _make_detector(
        predict_side_effect=lambda prompt, answer: (
            [{"token": "hallucinated", "pred": 1, "prob": 0.9}]
            if answer == "hallucinated"
            else [
                {"token": f"refusal{idx}", "pred": 0, "prob": 0.1} for idx in range(3)
            ]
            + [{"token": "<eos>", "pred": 1, "prob": 0.9}]
        )
    )
    with patch(DETECTOR_PATH, return_value=detector):
        result = detect_hallucinations(
            dataset=Dataset.from_list(
                [{"id": str(idx), "context": "context"} for idx in range(2)]
            ),
            predictions=[
                {"id": "0", "prediction_text": "hallucinated"},
                {"id": "1", "prediction_text": "refusal"},
            ],
            model="fixture-model",
            device=Device.CPU,
            cache_dir=str(tmp_path),
        )
        refusal_rate = detect_hallucinations(
            dataset=Dataset.from_list([{"id": "0", "context": "context"}]),
            predictions=[{"id": "0", "prediction_text": "refusal"}],
            model="fixture-model",
            device=Device.CPU,
            cache_dir=str(tmp_path),
        )
    assert result == pytest.approx(0.25)
    assert refusal_rate == pytest.approx(0.0)


def test_detector_uses_correct_model_id(
    metric: TokenHallucinationMetric,
    dataset_config: DummyDatasetConfig,
    benchmark_config: DummyBenchmarkConfig,
    make_dataset: t.Callable[[list[str]], Dataset],
) -> None:
    """Verify the model ID is built from dataset_config.main_language.code.

    Args:
        metric:
            Metric supplied to the test.
        dataset_config:
            Dataset configuration exercised by the test.
        benchmark_config:
            Benchmark configuration exercised by the test.
        make_dataset:
            Make dataset supplied to the test.
    """
    detector = _make_detector(
        predict_return=[{"token": "claim", "pred": 0, "prob": 0.1}]
    )
    dataset = make_dataset(["ctx1"])
    with patch(DETECTOR_PATH, return_value=detector) as mock_cls:
        metric(
            predictions=[
                {"id": "0", "prediction_text": "answer", "no_answer_probability": 0.0}
            ],
            references=[],
            dataset=dataset,
            dataset_config=dataset_config,  # ty: ignore[invalid-argument-type]
            benchmark_config=benchmark_config,  # ty: ignore[invalid-argument-type]
        )

    expected_model_id = (
        "EuroEval/mmBERT-small-multi-wiki-qa-synthetic-hallucinations-with-ragtruth-da"
    )
    mock_cls.assert_called_once_with(
        method="transformer",
        model_path=expected_model_id,
        device=Device.CPU,
        cache_dir=".euroeval_cache",
    )


def test_empty_answers_do_not_dilute_content_rate(
    metric: TokenHallucinationMetric,
    dataset_config: DummyDatasetConfig,
    benchmark_config: DummyBenchmarkConfig,
    make_dataset: t.Callable[[list[str]], Dataset],
) -> None:
    """Ignore records with no answer content when scoring a cohort.

    Args:
        metric: Metric supplied to the test.
        dataset_config: Dataset configuration exercised by the test.
        benchmark_config: Benchmark configuration exercised by the test.
        make_dataset: Make dataset supplied to the test.
    """
    detector = _make_detector()
    detector.predict_prompt.side_effect = [
        [{"token": "claim", "pred": 1, "prob": 0.9}],
        [{"token": "<eos>", "pred": 0, "prob": 0.1}],
        [{"token": "<sep>", "pred": 0, "prob": 0.1}],
    ]
    with patch(DETECTOR_PATH, return_value=detector):
        result = metric(
            predictions=[
                {"id": "0", "prediction_text": "claim"},
                {"id": "1", "prediction_text": ""},
                {"id": "2", "prediction_text": "  "},
            ],
            references=[],
            dataset=make_dataset(["context"] * 3),
            dataset_config=dataset_config,  # ty: ignore[invalid-argument-type]
            benchmark_config=benchmark_config,  # ty: ignore[invalid-argument-type]
        )
    assert result == pytest.approx(1.0)


def test_metric_initialization(metric: TokenHallucinationMetric) -> None:
    """Test that the metric is initialised with correct attributes.

    Args:
        metric:
            Metric supplied to the test.
    """
    assert metric.name == "hallucination_rate"
    assert metric.pretty_name == "Hallucination rate"
    assert callable(metric.postprocessing_fn)
    score, score_str = metric.postprocessing_fn(0.25)
    assert score == pytest.approx(25.0)
    assert score_str == "25.00%"


def test_module_level_instance() -> None:
    """Test that the module-level instance has the correct type."""
    assert isinstance(hallucination_metric, TokenHallucinationMetric)


def test_no_hallucinations_returns_zero(
    metric: TokenHallucinationMetric,
    dataset_config: DummyDatasetConfig,
    benchmark_config: DummyBenchmarkConfig,
    make_dataset: t.Callable[[list[str]], Dataset],
) -> None:
    """Return 0.0 when the detector finds no hallucinated tokens.

    Args:
        metric:
            Metric supplied to the test.
        dataset_config:
            Dataset configuration exercised by the test.
        benchmark_config:
            Benchmark configuration exercised by the test.
        make_dataset:
            Make dataset supplied to the test.
    """
    detector = _make_detector(
        predict_return=[{"token": "claim", "pred": 0, "prob": 0.1}]
    )
    dataset = make_dataset(["ctx1", "ctx2"])
    predictions = [
        {"id": "0", "prediction_text": "answer1", "no_answer_probability": 0.0},
        {"id": "1", "prediction_text": "answer2", "no_answer_probability": 0.0},
    ]
    with patch(DETECTOR_PATH, return_value=detector):
        result = metric(
            predictions=predictions,
            references=[],
            dataset=dataset,
            dataset_config=dataset_config,  # ty: ignore[invalid-argument-type]
            benchmark_config=benchmark_config,  # ty: ignore[invalid-argument-type]
        )
    assert result == pytest.approx(0.0)


def test_no_tokens_raises_invalid_benchmark(
    metric: TokenHallucinationMetric,
    dataset_config: DummyDatasetConfig,
    benchmark_config: DummyBenchmarkConfig,
    make_dataset: t.Callable[[list[str]], Dataset],
) -> None:
    """Raise InvalidBenchmark when no tokens are found in the predictions.

    Args:
        metric:
            Metric supplied to the test.
        dataset_config:
            Dataset configuration exercised by the test.
        benchmark_config:
            Benchmark configuration exercised by the test.
        make_dataset:
            Make dataset supplied to the test.
    """
    detector = _make_detector(predict_return=[])
    dataset = make_dataset(["ctx1"])
    predictions = [
        {"id": "0", "prediction_text": "answer", "no_answer_probability": 0.0}
    ]
    with patch(DETECTOR_PATH, return_value=detector):
        with pytest.raises(InvalidBenchmark):
            metric(
                predictions=predictions,
                references=[],
                dataset=dataset,
                dataset_config=dataset_config,  # ty: ignore[invalid-argument-type]
                benchmark_config=benchmark_config,  # ty: ignore[invalid-argument-type]
            )


def test_partial_hallucinations_returns_correct_rate(
    metric: TokenHallucinationMetric,
    dataset_config: DummyDatasetConfig,
    benchmark_config: DummyBenchmarkConfig,
    make_dataset: t.Callable[[list[str]], Dataset],
) -> None:
    """Return the correct fraction when only some tokens are hallucinated.

    Args:
        metric:
            Metric supplied to the test.
        dataset_config:
            Dataset configuration exercised by the test.
        benchmark_config:
            Benchmark configuration exercised by the test.
        make_dataset:
            Make dataset supplied to the test.
    """
    call_count = 0

    def predict_side_effect(
        prompt: str, answer: str
    ) -> list[dict[str, str | int | float]]:
        """Predict side effect for this test.

        Args:
            prompt:
                Prompt supplied to the test.
            answer:
                Answer supplied to the test.

        Returns:
            The value returned by the test helper.
        """
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return [{"token": "claim", "pred": 1, "prob": 0.9}]
        return [{"token": "claim", "pred": 0, "prob": 0.1}]

    detector = _make_detector(predict_side_effect=predict_side_effect)
    dataset = make_dataset(["ctx1", "ctx2"])
    predictions = [
        {"id": "0", "prediction_text": "hallucinated", "no_answer_probability": 0.0},
        {"id": "1", "prediction_text": "correct", "no_answer_probability": 0.0},
    ]
    with patch(DETECTOR_PATH, return_value=detector):
        result = metric(
            predictions=predictions,
            references=[],
            dataset=dataset,
            dataset_config=dataset_config,  # ty: ignore[invalid-argument-type]
            benchmark_config=benchmark_config,  # ty: ignore[invalid-argument-type]
        )
    assert result == pytest.approx(0.5)


def test_special_tokens_do_not_change_content_token_rate(
    metric: TokenHallucinationMetric,
    dataset_config: DummyDatasetConfig,
    benchmark_config: DummyBenchmarkConfig,
    make_dataset: t.Callable[[list[str]], Dataset],
) -> None:
    """Exclude detector outputs declared as tokenizer special tokens.

    Args:
        metric: Metric supplied to the test.
        dataset_config: Dataset configuration exercised by the test.
        benchmark_config: Benchmark configuration exercised by the test.
        make_dataset: Make dataset supplied to the test.
    """
    detector = _make_detector(
        predict_return=[
            {"token": "London", "pred": 1, "prob": 0.9},
            {"token": ".", "pred": 0, "prob": 0.1},
            {"token": "<eos>", "pred": 0, "prob": 0.1},
        ]
    )
    with patch(DETECTOR_PATH, return_value=detector):
        result = metric(
            predictions=[{"id": "0", "prediction_text": "London."}],
            references=[],
            dataset=make_dataset(["context"]),
            dataset_config=dataset_config,  # ty: ignore[invalid-argument-type]
            benchmark_config=benchmark_config,  # ty: ignore[invalid-argument-type]
        )
    assert result == pytest.approx(0.5)


def test_unknown_tokens_are_content_when_declared_special(tmp_path: Path) -> None:
    """Preserve unknown-token placeholders as answer content."""
    detector = _make_detector(
        predict_return=[
            {"token": "[UNK]", "pred": 1, "prob": 0.9},
            {"token": ".", "pred": 0, "prob": 0.1},
            {"token": "<eos>", "pred": 0, "prob": 0.1},
        ]
    )
    detector.detector.tokenizer.all_special_tokens = ["<eos>", "<sep>", "[UNK]"]
    detector.detector.tokenizer.unk_token = "[UNK]"
    with patch(DETECTOR_PATH, return_value=detector):
        result = detect_hallucinations(
            dataset=Dataset.from_list([{"id": "0", "context": "context"}]),
            predictions=[{"id": "0", "prediction_text": "[UNK]."}],
            model="fixture-model",
            device=Device.CPU,
            cache_dir=str(tmp_path),
        )
    assert result == pytest.approx(0.5)


def test_whitespace_answers_do_not_dilute_unsupported_content(tmp_path: Path) -> None:
    """Ignore whitespace-only answers when scoring mixed cohorts."""
    detector = _make_detector(
        predict_side_effect=lambda prompt, answer: (
            [{"token": "unsupported", "pred": 1, "prob": 0.9}]
            if answer == "unsupported"
            else [
                {"token": " ", "pred": 0, "prob": 0.1},
                {"token": "<eos>", "pred": 0, "prob": 0.1},
            ]
        )
    )
    with patch(DETECTOR_PATH, return_value=detector):
        result = detect_hallucinations(
            dataset=Dataset.from_list(
                [{"id": "0", "context": "a"}, {"id": "1", "context": "b"}]
            ),
            predictions=[
                {"id": "0", "prediction_text": "unsupported"},
                {"id": "1", "prediction_text": " "},
            ],
            model="fixture-model",
            device=Device.CPU,
            cache_dir=str(tmp_path),
        )
    assert result == pytest.approx(1.0)
