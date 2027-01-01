"""Tests for the `leaderboards.score_extraction` module."""

from __future__ import annotations

import json
import math

import pytest

from leaderboards.eee_validation import is_eee_record
from leaderboards.record_fields import get_raw_results
from leaderboards.score_extraction import (
    _is_better_metadata,
    extract_model_metadata,
    get_scored_count,
    group_results_by_model,
)
from leaderboards.task_metadata import task_metric_names


class TestExtractModelMetadata:
    """Tests for the `extract_model_metadata` function."""

    def test_all_standard_metadata_keys_present_for_all_models(self) -> None:
        """Regression test: all models have all standard metadata keys.

        Before the fix, extract_model_metadata() only set metadata fields when
        explicitly present in records, causing KeyError in generate_dataframe()
        which expects all standard columns to exist for every model.

        This test verifies that models with missing metadata fields still get
        all standard keys with appropriate defaults.
        """
        # Record with full metadata (use ollama/ prefix to avoid API calls)
        record_full = self._record(
            name="ollama/model-full",
            additional_details={
                "generative_type": "instruction_tuned",
                "commercially_licensed": True,
                "open": True,
                "merge": "false",
                "trained_from_scratch": True,
                "num_model_parameters": "7000000000",
                "vocabulary_size": "32000",
                "max_sequence_length": "4096",
                "model_url": "https://huggingface.co/ollama/model-full",
                "release_date": "2024-02-03",
            },
        )

        # Record lacking generative_type and other metadata
        record_missing = self._record(
            name="ollama/model-missing-generative-type",
            additional_details={
                # No generative_type field
                "commercially_licensed": False  # Explicit False should be preserved
            },
        )

        metadata = extract_model_metadata(results=[record_full, record_missing])

        # Both models should have all standard keys
        standard_keys = [
            "parameters",
            "vocabulary_size",
            "context",
            "generative_type",
            "commercial",
            "merge",
            "open",
            "release_date",
            "trained_from_scratch",
            "model_url",
        ]

        model_full_key = "ollama/model-full"
        model_missing_key = "ollama/model-missing-generative-type"

        # Model with full metadata should have all keys
        for key in standard_keys:
            assert key in metadata[model_full_key], (
                f"Model {model_full_key!r} missing key {key!r}"
            )

        # Model with missing metadata should also have all keys (with defaults)
        for key in standard_keys:
            assert key in metadata[model_missing_key], (
                f"Model {model_missing_key!r} missing key {key!r}"
            )

        # Verify specific default values for the model with missing metadata
        assert metadata[model_missing_key]["generative_type"] is None
        assert metadata[model_missing_key]["commercial"] is False  # Explicit False
        assert metadata[model_missing_key]["merge"] is False  # Default
        assert metadata[model_missing_key]["open"] is None  # Default
        assert metadata[model_missing_key]["release_date"] is None  # Default
        assert metadata[model_missing_key]["trained_from_scratch"] is None  # Default
        assert math.isnan(metadata[model_missing_key]["parameters"])
        assert math.isnan(metadata[model_missing_key]["vocabulary_size"])
        assert math.isnan(metadata[model_missing_key]["context"])
        # model_url should have generated fallback for ollama model
        assert metadata[model_missing_key]["model_url"] is not None
        assert "ollama.com" in metadata[model_missing_key]["model_url"]

        # Verify full metadata model has correct values
        assert metadata[model_full_key]["generative_type"] == "instruction_tuned"
        assert metadata[model_full_key]["commercial"] is True
        assert metadata[model_full_key]["merge"] is False
        assert metadata[model_full_key]["open"] is True
        assert metadata[model_full_key]["release_date"] == "2024-02-03"
        assert metadata[model_full_key]["trained_from_scratch"] is True
        assert metadata[model_full_key]["parameters"] == 7_000_000_000.0
        assert metadata[model_full_key]["vocabulary_size"] == 32_000.0
        assert metadata[model_full_key]["context"] == 4_096.0
        assert (
            metadata[model_full_key]["model_url"]
            == "https://huggingface.co/ollama/model-full"
        )

    def _record(
        self,
        name: str = "org/model",
        dataset: str = "angry-tweets",
        version: str = "17.6.0",
        additional_details: dict | None = None,
    ) -> dict:
        """Build a minimal EEE-style record.

        Args:
            name (optional):
                The model name. Defaults to "org/model".
            dataset (optional):
                The dataset name. Defaults to "angry-tweets".
            version (optional):
                The EuroEval version. Defaults to "17.6.0".
            additional_details (optional):
                Additional details to include. Defaults to None.

        Returns:
            A minimal EEE-style record.
        """
        additional: dict = {"dataset": dataset}
        if additional_details:
            additional.update(additional_details)
        return {
            "model_info": {"name": name, "additional_details": additional},
            "eval_library": {"version": version},
        }

    def test_explicit_model_url_replaces_fallback(self) -> None:
        """Regression test: explicit URL should replace generated fallback.

        Before the fix, if a record without model_url was processed before one
        with an explicit URL for the same model, the generated fallback blocked
        the explicit URL from being stored.
        """
        # First record without URL (fallback will be generated and stored)
        # Use ollama/ prefix so generate_ollama_url can generate URL without API calls
        record_no_url = self._record(
            name="ollama/model-fallback-first",
            additional_details={"commercially_licensed": True},
        )

        # Second record with explicit URL
        record_with_url = self._record(
            name="ollama/model-fallback-first",
            additional_details={"model_url": "https://explicit.example.com/model"},
        )

        metadata = extract_model_metadata(results=[record_no_url, record_with_url])
        model_key = "ollama/model-fallback-first"

        # Explicit URL should replace the generated fallback
        assert (
            metadata[model_key].get("model_url") == "https://explicit.example.com/model"
        )

    def test_fallback_model_url_does_not_overwrite_explicit(self) -> None:
        """Fallback URL should fill missing but not overwrite explicit URLs."""
        # First record with explicit URL. Use ollama/ prefix to avoid API calls
        record_with_url = self._record(
            name="ollama/model-explicit-url",
            additional_details={"model_url": "https://explicit.example.com/model"},
        )

        # Second record without URL (would generate fallback if first wasn't present)
        record_no_url = self._record(
            name="ollama/model-explicit-url", additional_details={}
        )

        metadata = extract_model_metadata(results=[record_with_url, record_no_url])
        model_key = "ollama/model-explicit-url"

        # Explicit URL should be preserved (not overwritten by generated fallback)
        assert (
            metadata[model_key].get("model_url") == "https://explicit.example.com/model"
        )

    def test_fallback_model_url_stores_when_missing(self) -> None:
        """Regression test: generated fallback URL should be stored when missing.

        Before the fix, model_url_present remained False after generating fallback,
        so the fallback URL was never stored.
        """
        # Record without explicit model_url (fallback will be generated)
        # Use ollama/ prefix so generate_ollama_url can generate URL without API calls
        record_no_url = self._record(
            name="ollama/test-model", additional_details={"commercially_licensed": True}
        )

        metadata = extract_model_metadata(results=[record_no_url])
        model_key = "ollama/test-model"

        # Fallback URL should be stored
        assert metadata[model_key].get("model_url") is not None
        assert "ollama.com" in metadata[model_key]["model_url"]

    def test_false_metadata_preserved_against_stale_none(self) -> None:
        """Legitimate False metadata should be preserved against stale None values.

        Regression test: models with merge=False, open=False, etc. should not
        have their explicit False values overwritten by later stale records
        with None/missing metadata.
        """
        # Record with explicit False values (legitimate metadata)
        record_with_false = self._record(
            name="org/model-false",
            additional_details={
                "commercially_licensed": False,
                "open": False,
                "merge": "false",
                "trained_from_scratch": False,
                "model_url": "https://huggingface.co/org/model-false",
            },
        )

        # Stale record with None/missing metadata
        stale = self._record(
            name="org/model-false",
            additional_details={
                "commercially_licensed": None,
                "open": None,
                "merge": None,
                "trained_from_scratch": None,
                "model_url": "https://huggingface.co/org/model-false",
            },
        )

        metadata = extract_model_metadata(results=[record_with_false, stale])
        model_key = "org/model-false"

        # Explicit False values should be preserved
        assert metadata[model_key].get("commercial") is False
        assert metadata[model_key].get("open") is False
        assert metadata[model_key].get("merge") is False
        assert metadata[model_key].get("trained_from_scratch") is False

    def test_false_not_overwritten_by_later_true(self) -> None:
        """Regression test: explicit False should not be overwritten by later True.

        Before the fix, truthiness checks like `if old_value := existing.get(...)`
        treated False as absent, allowing later True values to overwrite explicit False.
        """
        # First record with explicit False values
        record_false = self._record(
            name="org/model-bool-test",
            additional_details={
                "commercially_licensed": False,
                "open": False,
                "merge": "false",
                "trained_from_scratch": False,
                "model_url": "https://huggingface.co/org/model-bool-test",
            },
        )

        # Second record with True values (later in processing order)
        record_true = self._record(
            name="org/model-bool-test",
            additional_details={
                "commercially_licensed": True,
                "open": True,
                "merge": "true",
                "trained_from_scratch": True,
                "model_url": "https://huggingface.co/org/model-bool-test",
            },
        )

        metadata = extract_model_metadata(results=[record_false, record_true])
        model_key = "org/model-bool-test"

        # Explicit False values should be preserved (not overwritten by later True)
        assert metadata[model_key].get("commercial") is False
        assert metadata[model_key].get("open") is False
        assert metadata[model_key].get("merge") is False
        assert metadata[model_key].get("trained_from_scratch") is False

    def test_generated_fallback_preserved_when_no_explicit_url(self) -> None:
        """Regression test: generated fallback kept if no explicit URL arrives.

        When multiple records without explicit URLs are processed for the same model,
        the first generated fallback should be preserved.
        """
        # Two records without explicit URLs for the same model
        record_no_url_1 = self._record(
            name="ollama/model-multiple-fallbacks",
            additional_details={"commercially_licensed": True},
        )

        record_no_url_2 = self._record(
            name="ollama/model-multiple-fallbacks", additional_details={"open": True}
        )

        metadata = extract_model_metadata(results=[record_no_url_1, record_no_url_2])
        model_key = "ollama/model-multiple-fallbacks"

        # URL should be present (first generated fallback preserved)
        assert metadata[model_key].get("model_url") is not None
        assert "ollama.com" in metadata[model_key]["model_url"]

    def test_metadata_not_overwritten_by_stale_record(self) -> None:
        """Enriched metadata should not be overwritten by a stale record.

        Regression test for issue where misfiled results would override
        enriched metadata during extraction.
        """
        # Enriched record with full metadata
        enriched = self._record(
            name="Qwen/Qwen3.6-27B-FP8 (val)",
            additional_details={
                "commercially_licensed": True,
                "open": True,
                "merge": "false",
                "trained_from_scratch": True,
                "generative_type": "instruction_tuned",
                "model_url": "https://huggingface.co/Qwen/Qwen3.6-27B-FP8",
            },
        )

        # Stale record with missing/default metadata
        stale = self._record(
            name="Qwen/Qwen3.6-27B-FP8 (val)",
            additional_details={
                # No metadata fields - all defaults
                "dataset": "angry-tweets"
            },
        )

        # Process enriched first, then stale
        metadata = extract_model_metadata(results=[enriched, stale])

        # Model ID will be normalised by extract_model_ids_from_record
        model_key = "Qwen/Qwen3.6-27B-FP8 (val)"

        # Metadata should preserve enriched values
        assert metadata[model_key].get("commercial") is True
        assert metadata[model_key].get("open") is True
        assert metadata[model_key].get("merge") is False
        assert metadata[model_key].get("trained_from_scratch") is True
        assert metadata[model_key].get("generative_type") == "instruction_tuned"
        # model_url is preserved (exact format depends on generate_model_url)
        assert metadata[model_key].get("model_url") is not None

    def test_metadata_upgraded_when_better_data_arrives(self) -> None:
        """Metadata should be upgraded when a better record arrives later."""
        # Poor record first - needs model_url to avoid API call
        poor = self._record(
            name="org/model",
            additional_details={"model_url": "https://huggingface.co/org/model"},
        )

        # Rich record second
        rich = self._record(
            name="org/model",
            additional_details={
                "commercially_licensed": True,
                "open": True,
                "model_url": "https://huggingface.co/org/model",
            },
        )

        metadata = extract_model_metadata(results=[poor, rich])
        model_key = "org/model"

        assert metadata[model_key].get("commercial") is True
        assert metadata[model_key].get("open") is True

    def test_registered_context_fills_only_missing_historical_context(self) -> None:
        """Registered context is a display fallback and never replaces records."""
        missing = self._record(
            name="openai/gpt-6.3-astra",
            additional_details={"max_sequence_length": "-1"},
        )
        recorded = self._record(
            name="openai/gpt-6.3-astra",
            additional_details={"max_sequence_length": "65536"},
        )

        missing["eval_library"]["additional_details"] = {
            "few_shot": False,
            "validation_split": True,
        }
        metadata = extract_model_metadata(results=[missing])
        assert (
            metadata["openai/gpt-6.3-astra (zero-shot, val)"]["context"] == 1_050_000.0
        )
        assert (
            missing["model_info"]["additional_details"]["max_sequence_length"] == "-1"
        )

        metadata = extract_model_metadata(results=[recorded])
        assert metadata["openai/gpt-6.3-astra"]["context"] == 65_536.0

    def test_stale_record_does_not_override_enriched_metadata(self) -> None:
        """A stale record should not override enriched metadata.

        This simulates the case where misfiled records for other models end up
        in the same file, or records have null/default metadata.
        """
        enriched = self._record(
            name="Qwen/Qwen3.6-27B-FP8 (val)",
            additional_details={
                "commercially_licensed": True,
                "open": True,
                "merge": "false",
                "trained_from_scratch": True,
                "model_url": "https://huggingface.co/Qwen/Qwen3.6-27B-FP8",
            },
        )

        # Simulate a stale record with null/false defaults
        stale = self._record(
            name="Qwen/Qwen3.6-27B-FP8 (val)",
            additional_details={
                "commercially_licensed": False,  # Default
                "open": None,  # Missing
                "merge": "false",  # Default
                "trained_from_scratch": None,  # Missing
                "model_url": "https://huggingface.co/Qwen/Qwen3.6-27B-FP8",
            },
        )

        metadata = extract_model_metadata(results=[enriched, stale])
        model_key = "Qwen/Qwen3.6-27B-FP8 (val)"

        # Should preserve enriched values, not be downgraded
        assert metadata[model_key].get("commercial") is True
        assert metadata[model_key].get("open") is True
        assert metadata[model_key].get("trained_from_scratch") is True


class TestGroupResultsByModel:
    """Tests for the `group_results_by_model` function."""

    @pytest.mark.parametrize(
        ("dataset", "raw_scores", "expected_mean", "expected_std"),
        [
            ("angry-tweets", [60.0, 80.0], 70.0, 14.1421356237),
            ("angry-tweets", [60.0], 70.0, math.nan),
            ("valeu-da", [60.0, 80.0], 70.0, 10.0),
            ("valeu-da", [60.0], 70.0, math.nan),
            ("valeu-da", [70.0, 70.0], 70.0, 0.0),
            ("speed", [60.0, 80.0], 70.0, math.nan),
        ],
    )
    def test_bootstrap_interval_eligibility_and_sample_spread(
        self,
        dataset: str,
        raw_scores: list[float],
        expected_mean: float,
        expected_std: float,
    ) -> None:
        """Use sample spread only for eligible replicate-backed datasets.

        Args:
            dataset: Dataset controlling bootstrap eligibility.
            raw_scores: Per-iteration metric values.
            expected_mean: Stored point estimate to preserve.
            expected_std: Expected sample standard deviation or NaN.
        """
        task = {
            "angry-tweets": "sentiment-classification",
            "valeu-da": "european-values",
            "speed": "speed",
        }[dataset]
        metric = task_metric_names(task)[0]
        record = {
            "model_info": {"name": "org/model"},
            "eval_library": {
                "version": "17.6.0",
                "additional_details": {
                    "dataset": dataset,
                    "task": task,
                    "validation_split": True,
                    "few_shot": "false",
                    "raw_results": [{f"test_{metric}": value} for value in raw_scores],
                },
            },
            "evaluation_results": [
                {
                    "evaluation_name": f"test_{metric}",
                    "score_details": {"score": expected_mean},
                },
                {
                    "evaluation_name": f"test_{metric}_se",
                    "score_details": {"score": 999.0},
                },
            ],
        }

        grouped = group_results_by_model(results=[record])
        scores = next(
            dataset_scores
            for model_scores in grouped.values()
            if (dataset_scores := model_scores.get(dataset))
        )[0]

        assert scores[1] == expected_mean
        if math.isnan(expected_std):
            assert math.isnan(scores[2])
        else:
            assert scores[2] == pytest.approx(expected_std)

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ([-0.6, -0.8, float("nan"), float("inf"), -101, "bad"], [-60.0, -80.0]),
            ([-60, -80, 101, None], [-60.0, -80.0]),
        ],
    )
    def test_bootstrap_interval_negative_mcc_and_invalid_iterations(
        self, raw: list, expected: list[float]
    ) -> None:
        """Retain valid negative MCC without allowing invalid iterations through.

        Args:
            raw:
                Raw supplied to the test.
            expected:
                Expected value for this test case.
        """
        record = {
            "model_info": {"name": "org/model"},
            "eval_library": {
                "additional_details": {
                    "dataset": "angry-tweets",
                    "task": "sentiment-classification",
                    "raw_results": [{"test_mcc": value} for value in raw],
                }
            },
            "evaluation_results": [
                {"evaluation_name": "test_mcc", "score_details": {"score": -70.0}}
            ],
        }

        scores = group_results_by_model(results=[record])["org/model"]["angry-tweets"]
        assert scores[0][0] == expected
        assert scores[0][1] == -70.0
        assert scores[0][2] == pytest.approx(14.1421356237)

    @pytest.mark.parametrize(
        "raw_results",
        [None, 42, {}, "null", "true", "42", '{"test_mcc": 0.5}', '"text"', "["],
    )
    def test_non_list_raw_results_are_unavailable(self, raw_results: object) -> None:
        """Ignore malformed iteration containers without a score or denominator.

        Args:
            raw_results: Value stored in the EEE iteration field.
        """
        record = self._record_with_raw_results(raw_results=raw_results)
        assert is_eee_record(record=record)
        assert get_raw_results(record=record) is None
        assert group_results_by_model(results=[record]) == {}
        assert get_scored_count(record=record, dataset="angry-tweets") is None

    @staticmethod
    def _record_with_raw_results(raw_results: object) -> dict[str, object]:
        """Build a leaderboard result record with the supplied iteration field.

        Args:
            raw_results: Unparsed value to store in the raw results field.

        Returns:
            A minimal EEE record for AngryTweets.
        """
        return {
            "schema_version": "1.0",
            "model_info": {"name": "org/model"},
            "eval_library": {
                "additional_details": {
                    "dataset": "angry-tweets",
                    "task": "sentiment-classification",
                    "raw_results": raw_results,
                }
            },
            "evaluation_results": [
                {"evaluation_name": "test_mcc", "score_details": {"score": 62.0}}
            ],
        }

    def test_non_mcc_rejects_negative_and_out_of_range_scores(self) -> None:
        """Unsigned percentage metrics reject negative and over-100 samples."""
        record = {
            "model_info": {"name": "org/model"},
            "eval_library": {
                "additional_details": {
                    "dataset": "angry-tweets",
                    "task": "sentiment-classification",
                    "raw_results": [
                        {"test_macro_f1": value}
                        for value in (-1, 0.7, 0.8, 101, float("nan"))
                    ],
                }
            },
            "evaluation_results": [
                {"evaluation_name": "test_macro_f1", "score_details": {"score": 70.0}}
            ],
        }

        scores = group_results_by_model(results=[record])["org/model"]["angry-tweets"]
        assert scores[1][0] == [70.0, 80.0]
        assert scores[1][1] == 70.0

    @pytest.mark.parametrize("serialized", [False, True])
    def test_raw_result_lists_keep_existing_iteration_handling(
        self, serialized: bool
    ) -> None:
        """Group and count both representations of a raw result list.

        Args:
            serialized: Whether to encode the list as stored JSON text.
        """
        raw_results = [{"test_mcc": 0.5}, "invalid iteration"]
        record = self._record_with_raw_results(
            raw_results=json.dumps(raw_results) if serialized else raw_results
        )
        assert is_eee_record(record=record)
        assert get_raw_results(record=record) == raw_results
        scores = group_results_by_model(results=[record])["org/model"]["angry-tweets"]
        assert scores[0][0] == [50.0]
        assert scores[0][1] == 62.0
        assert get_scored_count(record=record, dataset="angry-tweets") == 4096

    def test_secondary_metric_keeps_its_declared_slot_when_primary_is_invalid(
        self,
    ) -> None:
        """Keep a valid secondary score from occupying the primary slot."""
        record = {
            "model_info": {"name": "org/model"},
            "eval_library": {
                "additional_details": {
                    "dataset": "angry-tweets",
                    "task": "sentiment-classification",
                    "raw_results": [
                        {"test_mcc": -0.5, "test_macro_f1": 0.7},
                        {"test_mcc": -0.4, "test_macro_f1": 0.8},
                    ],
                }
            },
            "evaluation_results": [
                {"evaluation_name": "test_mcc", "score_details": {"score": "NaN"}},
                {"evaluation_name": "test_macro_f1", "score_details": {"score": 75.0}},
            ],
        }
        valid_primary = {
            **record,
            "model_info": {"name": "org/valid"},
            "evaluation_results": [
                {"evaluation_name": "test_mcc", "score_details": {"score": -45.0}},
                {"evaluation_name": "test_macro_f1", "score_details": {"score": 75.0}},
            ],
        }

        grouped = group_results_by_model(results=[record, valid_primary])

        invalid_primary_scores = grouped["org/model"]["angry-tweets"]
        assert len(invalid_primary_scores) == 2
        assert invalid_primary_scores[0][0] == []
        assert math.isnan(invalid_primary_scores[0][1])
        assert math.isnan(invalid_primary_scores[0][2])
        assert invalid_primary_scores[1][0] == [70.0, 80.0]
        assert invalid_primary_scores[1][1] == 75.0
        assert invalid_primary_scores[1][2] == pytest.approx(7.0710678119)
        assert grouped["org/valid"]["angry-tweets"][0][1] == -45.0

    def test_split_agnostic_dataset_mirrored_onto_val_variant(self) -> None:
        """Regression: a no-validation-split dataset shows on both variant rows.

        Datasets without a validation split (e.g. MultiLoKo) carry
        ``validation_split=None`` and are grouped under the test-split variant
        id (``... (zero-shot)``). Their score must also surface on the matching
        ``(..., val)`` variant, so a model evaluated on the validation split for
        the rest of its datasets still shows the split-agnostic score.
        """
        # A regular validation-split run creates the "(zero-shot, val)" variant.
        val_record = self._make_record(
            dataset="angry-tweets",
            task="sentiment-classification",
            validation_split=True,
            score=61.0,
        )
        # A split-agnostic run (no validation split) lands under "(zero-shot)".
        none_record = self._make_record(
            dataset="multiloko-fr", task="knowledge", validation_split=None, score=42.0
        )

        result = group_results_by_model(results=[val_record, none_record])

        val_variant = "org/model (zero-shot, val)"
        test_variant = "org/model (zero-shot)"

        # The split-agnostic dataset appears under both variants...
        assert "multiloko-fr" in result[val_variant]
        assert "multiloko-fr" in result[test_variant]
        assert result[val_variant]["multiloko-fr"][0][1] == 42.0
        # ...while the genuine validation-split dataset stays on the val row only.
        assert "angry-tweets" in result[val_variant]
        assert "angry-tweets" not in result[test_variant]

    @staticmethod
    def _make_record(
        dataset: str, task: str, validation_split: bool | None, score: float
    ) -> dict:
        """Build a minimal EEE-style record for a given split configuration.

        Args:
            dataset:
                The dataset name.
            task:
                The task name (used to derive the primary metric).
            validation_split:
                The validation-split flag: True (val), False (test), or None
                (no validation split, i.e. split-agnostic).
            score:
                The score to record for the primary metric.

        Returns:
            A minimal EEE-style record.
        """
        additional: dict[str, object] = {
            "dataset": dataset,
            "task": task,
            "few_shot": "false",
            "raw_results": [{f"test_{task_metric_names(task)[0]}": score}],
        }
        if validation_split is not None:
            additional["validation_split"] = validation_split
        else:
            # Datasets without a validation split store an explicit ``None``.
            additional["validation_split"] = None
        metric = task_metric_names(task)[0]
        return {
            "model_info": {"name": "org/model"},
            "eval_library": {"version": "17.6.0", "additional_details": additional},
            "evaluation_results": [
                {"evaluation_name": f"test_{metric}", "score_details": {"score": score}}
            ],
        }

    def test_split_agnostic_dataset_not_mirrored_without_val_variant(self) -> None:
        """A split-agnostic dataset is not mirrored when no val variant exists.

        If a model was only ever run on the test split, there is no
        ``(..., val)`` variant to mirror onto, so no phantom validation row is
        created.
        """
        test_record = self._make_record(
            dataset="angry-tweets",
            task="sentiment-classification",
            validation_split=False,
            score=61.0,
        )
        none_record = self._make_record(
            dataset="multiloko-fr", task="knowledge", validation_split=None, score=42.0
        )

        result = group_results_by_model(results=[test_record, none_record])

        # Only the test-split variant exists; no "(zero-shot, val)" row appears.
        assert "org/model (zero-shot, val)" not in result
        assert "multiloko-fr" in result["org/model (zero-shot)"]

    def test_std_err_fallback_computed_from_scaled_raw_scores(self) -> None:
        """Test fallback std_err computation when test_mcc_se is absent.

        When no std_err is provided in the record, it should be computed from
        the scaled raw scores using the standard error formula.
        """
        # Build a minimal EEE-style record with raw scores in [0, 1] range
        # but NO test_mcc_se evaluation (fallback path)
        record = {
            "model_info": {"name": "org/model"},
            "eval_library": {
                "version": "17.6.0",
                "additional_details": {
                    "dataset": "angry-tweets",
                    "task": "sentiment-classification",
                    # Raw scores in [0, 1] range (will be scaled to [0, 100])
                    "raw_results": [{"test_mcc": 0.60}, {"test_mcc": 0.62}],
                },
            },
            "evaluation_results": [
                # Only the primary metric, NO test_mcc_se
                {"evaluation_name": "test_mcc", "score_details": {"score": 61.86}}
            ],
        }

        result = group_results_by_model(results=[record])

        # Extract the grouped result
        model_data = result["org/model"]["angry-tweets"][0]
        raw_scores, total_score, std_err = model_data

        # Raw scores should be scaled from [0, 1] to [0, 100]
        assert raw_scores == [60.0, 62.0]
        # Total score is already postprocessed (not scaled here)
        assert total_score == 61.86
        assert std_err == pytest.approx(1.4142135623730951)

    def test_std_err_scaled_with_raw_scores(self) -> None:
        """Recompute bootstrap spread from raw scores in displayed units.

        A stored legacy interval halfwidth is not a bootstrap standard error.
        """
        # Build a minimal EEE-style record with raw scores in [0, 1] range
        record = {
            "model_info": {"name": "org/model"},
            "eval_library": {
                "version": "17.6.0",
                "additional_details": {
                    "dataset": "angry-tweets",
                    "task": "sentiment-classification",
                    # Raw scores in [0, 1] range (will be scaled to [0, 100])
                    "raw_results": [{"test_mcc": 0.60}, {"test_mcc": 0.62}],
                },
            },
            "evaluation_results": [
                {"evaluation_name": "test_mcc", "score_details": {"score": 61.86}},
                {"evaluation_name": "test_mcc_se", "score_details": {"score": 0.01}},
            ],
        }

        result = group_results_by_model(results=[record])

        # Extract the grouped result
        model_data = result["org/model"]["angry-tweets"][0]
        raw_scores, total_score, std_err = model_data

        # Raw scores should be scaled from [0, 1] to [0, 100]
        assert raw_scores == [60.0, 62.0]
        # Total score is already postprocessed (not scaled here)
        assert total_score == 61.86
        assert std_err == pytest.approx(1.4142135623730951)


class TestIsBetterMetadata:
    """Tests for the `_is_better_metadata` helper function."""

    def test_prefers_non_empty_generative_type(self) -> None:
        """For generative_type, non-empty is preferred over empty."""
        assert (
            _is_better_metadata(
                new_value="instruction_tuned", old_value=None, field="generative_type"
            )
            is True
        )
        assert (
            _is_better_metadata(
                new_value=None, old_value="instruction_tuned", field="generative_type"
            )
            is False
        )

    def test_prefers_non_empty_model_url(self) -> None:
        """For model_url, non-empty is preferred over empty."""
        assert (
            _is_better_metadata(
                new_value="https://example.com", old_value=None, field="model_url"
            )
            is True
        )
        assert (
            _is_better_metadata(
                new_value=None, old_value="https://example.com", field="model_url"
            )
            is False
        )

    def test_prefers_non_nan_over_nan_for_floats(self) -> None:
        """For float fields, non-NaN is preferred over NaN."""
        assert (
            _is_better_metadata(
                new_value=1000000.0, old_value=float("nan"), field="parameters"
            )
            is True
        )
        assert (
            _is_better_metadata(
                new_value=float("nan"), old_value=1000000.0, field="parameters"
            )
            is False
        )

    @pytest.mark.parametrize(
        "field", ["commercial", "merge", "open", "trained_from_scratch"]
    )
    def test_prefers_present_over_absent_for_booleans(self, field: str) -> None:
        """Present boolean metadata is preferred over absent metadata.

        Args:
            field:
                Field supplied to the test.
        """
        assert _is_better_metadata(new_value=True, old_value=None, field=field) is True
        assert _is_better_metadata(new_value=False, old_value=None, field=field) is True
        assert _is_better_metadata(new_value=None, old_value=True, field=field) is False
        assert (
            _is_better_metadata(new_value=None, old_value=False, field=field) is False
        )
        assert (
            _is_better_metadata(new_value=False, old_value=False, field=field) is False
        )


def test_explicit_zero_shot_classifier_metadata_survives_stale_records() -> None:
    """Use the EEE model type even when an older result lacks it."""
    enriched = {
        "model_info": {
            "name": "ollama/classifier",
            "additional_details": {"model_type": "zero_shot_classifier"},
            "inference_engine": {"name": "laya"},
        }
    }
    stale = {"model_info": {"name": "ollama/classifier"}}

    metadata = extract_model_metadata(results=[stale, enriched, stale])

    assert metadata["ollama/classifier"]["model_type"] == "zero_shot_classifier"
