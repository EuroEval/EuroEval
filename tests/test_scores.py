"""Tests for the `scores` module."""

from typing import Generator

import numpy as np
import pytest

from euroeval.metrics import Metric
from euroeval.scores import aggregate_scores, log_scores
from euroeval.types import FailedInstance, ScoreDict


class TestAggregateScores:
    """Tests for the `aggregate_scores` function."""

    def test_bootstrap_ci_does_not_shrink_with_replicate_count(
        self, metric: Metric
    ) -> None:
        """Use the raw bootstrap spread as the confidence interval scale.

        Args:
            metric:
                Metric supplied to the test.
        """
        short = [{f"test_{metric.name}": value} for value in (0.0, 2.0)]
        long = [{f"test_{metric.name}": value} for value in (0.0, 2.0) * 20]

        assert aggregate_scores(scores=short, metric=metric)[1] == pytest.approx(
            1.96 * np.sqrt(2)
        )
        assert aggregate_scores(scores=long, metric=metric)[1] > 1.9

    def test_bootstrap_ci_is_unavailable_for_nonbootstrap_iterations(
        self, metric: Metric
    ) -> None:
        """Non-bootstrap iteration spreads are not reported as bootstrap intervals.

        Args:
            metric:
                Metric supplied to the test.
        """
        scores = [{f"test_{metric.name}": value} for value in (0.0, 1.0, 2.0)]

        assert np.isnan(
            aggregate_scores(scores=scores, metric=metric, bootstrap=False)[1]
        )

    def test_bootstrap_interval_scores(
        self, scores: list[dict[str, float]], metric: Metric
    ) -> None:
        """Test that `aggregate_scores` works when scores are provided.

        Args:
            scores:
                Scores supplied to the test.
            metric:
                Metric supplied to the test.
        """
        # Aggregate scores using the `agg_scores` function
        agg_scores = aggregate_scores(scores=scores, metric=metric)

        # Derive the point mean and sample spread from the raw bootstrap scores.
        test_scores = [dct[f"test_{metric.name}"] for dct in scores]
        test_mean = np.mean(test_scores)
        test_se = 1.96 * np.std(test_scores, ddof=1)

        # Assert that `aggregate_scores` computed the same
        assert agg_scores == (test_mean, test_se)

    def test_no_scores(self, metric: Metric) -> None:
        """Test that `aggregate_scores` works when no scores are provided.

        Args:
            metric:
                Metric supplied to the test.
        """
        agg_scores = aggregate_scores(scores=list(), metric=metric)
        assert np.isnan(agg_scores).all()


class TestLogScores:
    """Tests for the `log_scores` function."""

    @pytest.fixture(scope="class")
    def logged_scores(
        self, metric: Metric, scores: list[dict[str, float]]
    ) -> Generator[ScoreDict, None, None]:
        """Yields the logged scores.

        Args:
            metric:
                Metric supplied to the test.
            scores:
                Scores supplied to the test.

        Yields:
            The logged scores.
        """
        yield log_scores(
            dataset_name="dataset",
            metrics=[metric],
            scores=scores,
            model_id="model_id",
            model_revision="main",
            model_param=None,
        )

    def test_num_failed_instances_defaults_to_zero(self, metric: Metric) -> None:
        """Test that `log_scores` defaults `num_failed_instances` to 0.0 when absent.

        Args:
            metric:
                Metric supplied to the test.
        """
        scores_without_failures = [
            {f"test_{metric.name}": 0.50},
            {f"test_{metric.name}": 0.55},
        ]
        result = log_scores(
            dataset_name="dataset",
            metrics=[metric],
            scores=scores_without_failures,
            model_id="model_id",
            model_revision="main",
            model_param=None,
        )
        total_dict = result["total"]
        assert total_dict["num_failed_instances"] == 0.0  # ty: ignore[index]  # ty:ignore[ignore-comment-unknown-rule, invalid-argument-type]

    def test_num_failed_instances_sums_across_iterations(self, metric: Metric) -> None:
        """Test that `log_scores` sums `num_failed_instances` across iterations.

        Args:
            metric:
                Metric supplied to the test.
        """
        scores_with_failures = [
            {
                f"test_{metric.name}": 0.50,
                "failed_instances": [
                    FailedInstance(sample_index=0, error="err"),
                    FailedInstance(sample_index=1, error="err"),
                ],
            },
            {
                f"test_{metric.name}": 0.55,
                "failed_instances": [
                    FailedInstance(sample_index=2, error="err"),
                    FailedInstance(sample_index=3, error="err"),
                    FailedInstance(sample_index=4, error="err"),
                ],
            },
            {f"test_{metric.name}": 0.60, "failed_instances": []},
        ]
        result = log_scores(
            dataset_name="dataset",
            metrics=[metric],
            scores=scores_with_failures,
            model_id="model_id",
            model_revision="main",
            model_param=None,
        )
        total_dict = result["total"]
        assert total_dict["num_failed_instances"] == 5.0  # ty: ignore[index]  # ty:ignore[ignore-comment-unknown-rule, invalid-argument-type]

    def test_output_structure(
        self, logged_scores: ScoreDict, scores: list[dict[str, float]]
    ) -> None:
        """The logged result has the expected shape and preserves raw scores.

        Args:
            logged_scores:
                Logged scores supplied to the test.
            scores:
                Scores supplied to the test.
        """
        assert isinstance(logged_scores, dict)
        assert sorted(logged_scores.keys()) == ["raw", "total"]
        assert logged_scores["raw"] == scores

    def test_total_scores_keys(self, logged_scores: ScoreDict, metric: Metric) -> None:
        """Test that `log_scores` returns a dictionary with the correct keys.

        Args:
            logged_scores:
                Logged scores supplied to the test.
            metric:
                Metric supplied to the test.
        """
        total_dict = logged_scores["total"]
        assert sorted(total_dict.keys()) == sorted(
            [f"test_{metric.name}", f"test_{metric.name}_se", "num_failed_instances"]
        )

    def test_total_scores_values_are_floats(self, logged_scores: ScoreDict) -> None:
        """Test that `log_scores` returns a dictionary with float values.

        Args:
            logged_scores:
                Logged scores supplied to the test.
        """
        total_dict = logged_scores["total"]
        for val in total_dict.values():
            assert isinstance(val, float)


@pytest.fixture(scope="module")
def scores(metric: Metric) -> Generator[list[dict[str, float]], None, None]:
    """Yield a dictionary of scores.

    Args:
        metric:
            Metric supplied to the test.

    Yields:
        A dictionary of scores.
    """
    yield [
        {f"test_{metric.name}": 0.50},
        {f"test_{metric.name}": 0.55},
        {f"test_{metric.name}": 0.60},
    ]
