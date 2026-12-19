"""Tests for the `sacrebleu` metrics module."""

import collections.abc as c
import typing as t

import pytest
from datasets import Dataset

from euroeval.enums import Device, GenerativeType
from euroeval.languages import BULGARIAN, ENGLISH, MONTENEGRIN, SERBIAN, Language
from euroeval.metrics.sacrebleu import (
    ChrF,
    chrf2_metric,
    chrf2pp_metric,
    chrf3_metric,
    chrf3pp_metric,
    chrf4_metric,
    chrf4pp_metric,
)
from euroeval.tasks import SUMM, TRANSLATION


class DummyBenchmarkConfig:
    """Dummy benchmark config for testing."""

    device = Device.CPU
    generative_type = GenerativeType.INSTRUCTION_TUNED


@pytest.fixture
def dummy_benchmark_config() -> t.Generator[DummyBenchmarkConfig, None, None]:
    """Yield a dummy benchmark config (not used by ChrF metric).

    Yields:
        A benchmark configuration for the metric tests.
    """
    yield DummyBenchmarkConfig()


class DummyDatasetConfig:
    """Dummy dataset config for testing."""

    task = SUMM
    languages: list[Language] = [ENGLISH]

    @property
    def main_language(self) -> Language:
        """The dataset's main language.

        Returns:
            The first configured language.
        """
        return self.languages[0]


@pytest.fixture
def dummy_dataset_config() -> t.Generator[DummyDatasetConfig, None, None]:
    """Yield a dummy dataset config (not used by ChrF metric).

    Yields:
        A dataset configuration for the metric tests.
    """
    # The ChrF metric doesn't actually use dataset_config or benchmark_config
    # We return None-like objects that won't cause issues
    yield DummyDatasetConfig()


@pytest.mark.parametrize(
    ("word_order", "beta", "predictions", "references"),
    [
        (0, 2, ["hello world"], ["hello world"]),
        (0, 3, ["hello world"], ["hello world"]),
        (0, 4, ["hello world"], ["hello world"]),
        (2, 2, ["hello world"], ["hello world"]),
        (2, 4, ["hello world"], ["hello world"]),
    ],
)
def test_all_chrff_variants(
    word_order: int,
    beta: int,
    predictions: list[str],
    references: list[str],
    make_dataset: c.Callable[[list[str], list[str]], Dataset],
    dummy_dataset_config: DummyDatasetConfig,
    dummy_benchmark_config: DummyBenchmarkConfig,
) -> None:
    """Test all ChrF variants with matching predictions.

    Args:
        word_order:
            Word order supplied to the test.
        beta:
            Beta supplied to the test.
        predictions:
            Predictions supplied to the test.
        references:
            References supplied to the test.
        make_dataset:
            Make dataset supplied to the test.
        dummy_dataset_config:
            Dummy dataset config supplied to the test.
        dummy_benchmark_config:
            Dummy benchmark config supplied to the test.
    """
    dataset: Dataset = make_dataset(predictions, references)

    metric: ChrF = ChrF(word_order=word_order, beta=beta)
    metric = metric.download(".cache")

    score = metric(
        predictions=predictions,
        references=references,
        dataset=dataset,
        dataset_config=dummy_dataset_config,  # ty: ignore[invalid-argument-type]
        benchmark_config=dummy_benchmark_config,  # ty: ignore[invalid-argument-type]
    )

    assert score is not None
    # CHRF returns scores as percentages (0-100)
    assert score == pytest.approx(100.0, abs=0.01)


@pytest.fixture
def make_dataset() -> c.Generator[
    c.Callable[[list[str], list[str]], Dataset], None, None
]:
    """Create a dataset from predictions and references.

    Yields:
        A function that takes predictions and references and returns a Dataset.
    """

    def _make(predictions: list[str], references: list[str]) -> Dataset:
        """Make for this test.

        Args:
            predictions:
                Predictions supplied to the test.
            references:
                References supplied to the test.

        Returns:
            The value returned by the test helper.
        """
        return Dataset.from_list(
            [{"prediction": p, "reference": r} for p, r in zip(predictions, references)]
        )

    yield _make


def test_chrf_does_not_transliterate_single_script_translation_target(
    make_dataset: c.Callable[[list[str], list[str]], Dataset],
    dummy_benchmark_config: DummyBenchmarkConfig,
) -> None:
    """A target not flagged as multi-script (Bulgarian) is not transliterated.

    Args:
        make_dataset:
            Make dataset supplied to the test.
        dummy_benchmark_config:
            Dummy benchmark config supplied to the test.
    """
    # Same content as the Serbian case, but Bulgarian is single-script, so the Latin
    # prediction and Cyrillic reference share almost no characters and score low.
    predictions: list[str] = ["Srećna vam subota."]
    references: list[str] = ["Срећна вам субота."]
    dataset: Dataset = make_dataset(predictions, references)

    score = chrf3pp_metric(
        predictions=predictions,
        references=references,
        dataset=dataset,
        dataset_config=DummyTranslationDatasetConfig(target=BULGARIAN),  # ty: ignore[invalid-argument-type]
        benchmark_config=dummy_benchmark_config,  # ty: ignore[invalid-argument-type]
    )

    assert score is not None
    assert score < 10.0


class DummyTranslationDatasetConfig:
    """Dummy translation dataset config targeting a given language."""

    def __init__(self, target: Language) -> None:
        """Initialise with the translation target language.

        Args:
            target:
                Target supplied to the test.
        """
        self.task = TRANSLATION
        self.languages: list[Language] = [target]
        self._target = target

    @property
    def main_language(self) -> tuple[Language, Language]:
        """The translation dataset's language pair.

        Returns:
            English as the source and the configured target language.
        """
        return (ENGLISH, self._target)


@pytest.mark.parametrize(
    ("predictions", "references"),
    [(["с\u0301 з\u0301"], ["ś ź"]), (["ś ź"], ["с\u0301 з\u0301"])],
)
def test_chrf_normalizes_montenegrin_translation_text(
    predictions: list[str],
    references: list[str],
    make_dataset: c.Callable[[list[str], list[str]], Dataset],
    dummy_benchmark_config: DummyBenchmarkConfig,
) -> None:
    """Equivalent Montenegrin Cyrillic and Latin forms score identically.

    Args:
        predictions: The model predictions.
        references: The reference text.
        make_dataset: Make dataset supplied to the test.
        dummy_benchmark_config: Benchmark config supplied to the test.
    """
    dataset: Dataset = make_dataset(predictions, references)

    score = chrf3pp_metric(
        predictions=predictions,
        references=references,
        dataset=dataset,
        dataset_config=DummyTranslationDatasetConfig(target=MONTENEGRIN),  # ty: ignore[invalid-argument-type]
        benchmark_config=dummy_benchmark_config,  # ty: ignore[invalid-argument-type]
    )

    assert score == pytest.approx(100.0, abs=0.01)


def test_chrf_normalizes_unicode_for_nontranslation(
    make_dataset: c.Callable[[list[str], list[str]], Dataset],
    dummy_dataset_config: DummyDatasetConfig,
    dummy_benchmark_config: DummyBenchmarkConfig,
) -> None:
    """Canonical Unicode equivalents score identically for nontranslation tasks.

    Args:
        make_dataset: Make dataset supplied to the test.
        dummy_dataset_config: Dataset config supplied to the test.
        dummy_benchmark_config: Benchmark config supplied to the test.
    """
    predictions: list[str] = ["café"]
    references: list[str] = ["cafe\u0301"]
    dataset: Dataset = make_dataset(predictions, references)

    score = chrf3pp_metric(
        predictions=predictions,
        references=references,
        dataset=dataset,
        dataset_config=dummy_dataset_config,  # ty: ignore[invalid-argument-type]
        benchmark_config=dummy_benchmark_config,  # ty: ignore[invalid-argument-type]
    )

    assert score == pytest.approx(100.0, abs=0.01)


@pytest.mark.parametrize(("predictions", "references"), [("cafe", "café"), ("A", "Ａ")])
def test_chrf_preserves_accents_and_compatibility_distinctions(
    predictions: str,
    references: str,
    make_dataset: c.Callable[[list[str], list[str]], Dataset],
    dummy_dataset_config: DummyDatasetConfig,
    dummy_benchmark_config: DummyBenchmarkConfig,
) -> None:
    """NFC normalization preserves accents and compatibility distinctions.

    Args:
        predictions: The model prediction.
        references: The reference text.
        make_dataset: Make dataset supplied to the test.
        dummy_dataset_config: Dataset config supplied to the test.
        dummy_benchmark_config: Benchmark config supplied to the test.
    """
    prediction_list: list[str] = [predictions]
    reference_list: list[str] = [references]
    dataset: Dataset = make_dataset(prediction_list, reference_list)

    score = chrf3pp_metric(
        predictions=prediction_list,
        references=reference_list,
        dataset=dataset,
        dataset_config=dummy_dataset_config,  # ty: ignore[invalid-argument-type]
        benchmark_config=dummy_benchmark_config,  # ty: ignore[invalid-argument-type]
    )

    assert score is not None
    assert score < 100.0


def test_chrf_transliterates_multi_script_translation_target(
    make_dataset: c.Callable[[list[str], list[str]], Dataset],
    dummy_benchmark_config: DummyBenchmarkConfig,
) -> None:
    """A Latin-script Serbian prediction should match its Cyrillic reference.

    Args:
        make_dataset:
            Make dataset supplied to the test.
        dummy_benchmark_config:
            Dummy benchmark config supplied to the test.
    """
    predictions: list[str] = ["Srećna vam subota."]
    references: list[str] = ["Срећна вам субота."]
    dataset: Dataset = make_dataset(predictions, references)

    score = chrf3pp_metric(
        predictions=predictions,
        references=references,
        dataset=dataset,
        dataset_config=DummyTranslationDatasetConfig(target=SERBIAN),  # ty: ignore[invalid-argument-type]
        benchmark_config=dummy_benchmark_config,  # ty: ignore[invalid-argument-type]
    )

    assert score is not None
    # After transliterating both sides to Latin the texts are identical.
    assert score == pytest.approx(100.0, abs=0.01)


def test_chrff_different_word_orders(
    make_dataset: c.Callable[[list[str], list[str]], Dataset],
    dummy_dataset_config: DummyDatasetConfig,
    dummy_benchmark_config: DummyBenchmarkConfig,
) -> None:
    """Test that different word orders produce different scores.

    Args:
        make_dataset:
            Make dataset supplied to the test.
        dummy_dataset_config:
            Dummy dataset config supplied to the test.
        dummy_benchmark_config:
            Dummy benchmark config supplied to the test.
    """
    predictions: list[str] = ["the quick brown fox jumps over the lazy dog"]
    references: list[str] = ["a quick brown dog jumps over the lazy fox"]

    dataset: Dataset = make_dataset(predictions, references)

    # Word order 0 (no bi-grams)
    metric_0: ChrF = ChrF(word_order=0, beta=2)
    score_0: float | None = metric_0(
        predictions=predictions,
        references=references,
        dataset=dataset,
        dataset_config=dummy_dataset_config,  # ty: ignore[invalid-argument-type]
        benchmark_config=dummy_benchmark_config,  # ty: ignore[invalid-argument-type]
    )

    # Word order 2 (with bi-grams)
    metric_2: ChrF = ChrF(word_order=2, beta=2)
    score_2: float | None = metric_2(
        predictions=predictions,
        references=references,
        dataset=dataset,
        dataset_config=dummy_dataset_config,  # ty: ignore[invalid-argument-type]
        benchmark_config=dummy_benchmark_config,  # ty: ignore[invalid-argument-type]
    )

    # Scores should be different due to different word order handling
    assert score_0 is not None
    assert score_2 is not None
    assert score_0 != score_2


def test_chrff_empty_predictions(
    make_dataset: c.Callable[[list[str], list[str]], Dataset],
    dummy_dataset_config: DummyDatasetConfig,
    dummy_benchmark_config: DummyBenchmarkConfig,
) -> None:
    """Test ChrF metric with empty predictions returns 1.0.

    Args:
        make_dataset:
            Make dataset supplied to the test.
        dummy_dataset_config:
            Dummy dataset config supplied to the test.
        dummy_benchmark_config:
            Dummy benchmark config supplied to the test.
    """
    dataset: Dataset = make_dataset([], [])

    score = chrf3pp_metric(
        predictions=[],
        references=[],
        dataset=dataset,
        dataset_config=dummy_dataset_config,  # ty: ignore[invalid-argument-type]
        benchmark_config=dummy_benchmark_config,  # ty: ignore[invalid-argument-type]
    )

    # When there are no predictions, the metric returns 1.0 (perfect score)
    assert score == 1.0


def test_chrff_metric_download() -> None:
    """Test that the download method returns the same metric instance."""
    metric = chrf3pp_metric
    downloaded_metric: ChrF = metric.download("/tmp/test_cache")

    assert downloaded_metric is metric


def test_chrff_partial_match(
    make_dataset: c.Callable[[list[str], list[str]], Dataset],
    dummy_dataset_config: DummyDatasetConfig,
    dummy_benchmark_config: DummyBenchmarkConfig,
) -> None:
    """Test ChrF metric with partial matches.

    Args:
        make_dataset:
            Make dataset supplied to the test.
        dummy_dataset_config:
            Dummy dataset config supplied to the test.
        dummy_benchmark_config:
            Dummy benchmark config supplied to the test.
    """
    predictions: list[str] = ["hello world", "test case one", "another test"]
    references: list[str] = ["hello there", "test case two", "different text"]

    dataset: Dataset = make_dataset(predictions, references)

    score = chrf3pp_metric(
        predictions=predictions,
        references=references,
        dataset=dataset,
        dataset_config=dummy_dataset_config,  # ty: ignore[invalid-argument-type]
        benchmark_config=dummy_benchmark_config,  # ty: ignore[invalid-argument-type]
    )

    assert score is not None
    # CHRF returns scores as percentages (0-100)
    # Should be between 0 and 100 since there are partial matches
    assert 0 < score < 100


@pytest.mark.parametrize(
    ("predictions", "references", "expected_score"),
    [
        (["hello world", "test sentence"], ["hello world", "test sentence"], 100.0),
        (["abc", "xyz"], ["def", "uvw"], pytest.approx(0.0, abs=10.0)),
        (
            ["the cat sat on the mat", "the cat sat"],
            ["the cat sat on the mat", "the cat sat"],
            100.0,
        ),
    ],
)
def test_chrffully_matches_predictions(
    predictions: list[str],
    references: list[str],
    expected_score: float,
    make_dataset: c.Callable[[list[str], list[str]], Dataset],
    dummy_dataset_config: DummyDatasetConfig,
    dummy_benchmark_config: DummyBenchmarkConfig,
) -> None:
    """Test ChrF metric with fully matching predictions.

    Args:
        predictions:
            Predictions supplied to the test.
        references:
            References supplied to the test.
        expected_score:
            Expected score for this case.
        make_dataset:
            Make dataset supplied to the test.
        dummy_dataset_config:
            Dummy dataset config supplied to the test.
        dummy_benchmark_config:
            Dummy benchmark config supplied to the test.
    """
    dataset: Dataset = make_dataset(predictions, references)

    score = chrf3pp_metric(
        predictions=predictions,
        references=references,
        dataset=dataset,
        dataset_config=dummy_dataset_config,  # ty: ignore[invalid-argument-type]
        benchmark_config=dummy_benchmark_config,  # ty: ignore[invalid-argument-type]
    )

    assert score is not None
    # CHRF returns scores as percentages (0-100)
    assert pytest.approx(score, abs=0.01) == expected_score


@pytest.mark.parametrize(
    ("metric", "expected_name", "expected_beta", "expected_word_order"),
    [
        (chrf2_metric, "chr_f2", 2, 0),
        (chrf3_metric, "chr_f3", 3, 0),
        (chrf4_metric, "chr_f4", 4, 0),
        (chrf2pp_metric, "chr_f2pp", 2, 2),
        (chrf3pp_metric, "chr_f3pp", 3, 2),
        (chrf4pp_metric, "chr_f4pp", 4, 2),
    ],
)
def test_metric_initialization(
    metric: ChrF, expected_name: str, expected_beta: int, expected_word_order: int
) -> None:
    """Test that metrics are initialized with correct parameters.

    Args:
        metric:
            Metric supplied to the test.
        expected_name:
            Expected name for this case.
        expected_beta:
            Expected beta for this case.
        expected_word_order:
            Expected word order for this case.
    """
    assert metric.name == expected_name
    assert metric.beta == expected_beta
    assert metric.word_order == expected_word_order
    assert metric.pretty_name.startswith("ChrF")
    assert metric.postprocessing_fn is not None


def test_postprocessing_fn() -> None:
    """Test that the postprocessing function works correctly."""
    score: float = 75.0  # CHRF returns scores as percentages (0-100)

    (processed_score, score_str) = chrf3pp_metric.postprocessing_fn(score)

    # The postprocessing function returns the score as-is (already a percentage)
    # and formats it as a string with "%"
    assert processed_score == 75.0
    assert score_str == "75.00%"
