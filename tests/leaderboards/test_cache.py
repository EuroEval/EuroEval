"""Tests for the cache module."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from leaderboards.cache import Cache


class TestCacheFromResultsDir:
    """Tests for Cache.from_results_dir with tree structure."""

    def test_empty_directory_returns_empty_cache(self, tmp_path: Path) -> None:
        """Should return empty cache for directory with no JSON files.

        Args:
            tmp_path:
                Temporary directory for files created by the test.
        """
        (tmp_path / "empty_model").mkdir()

        cache = Cache.from_results_dir(results_dir=tmp_path)

        # Cache should be empty
        assert len(cache.commercially_licensed) == 0
        assert len(cache.open) == 0
        assert len(cache.trained_from_scratch) == 0

    def test_loads_from_tree_structure(self, tmp_path: Path) -> None:
        """Should load records from the tree structure.

        Args:
            tmp_path:
                Temporary directory for files created by the test.
        """
        model_dir = tmp_path / "test_model"
        model_dir.mkdir()

        # Record with some metadata to ensure cache populates
        record = _make_eee_record(
            model_id="test/model", model_name="test/model", open_license=True
        )
        json_file = model_dir / "dataset1__test__zeroshot.json"
        json_file.write_text(json.dumps(record))

        cache = Cache.from_results_dir(results_dir=tmp_path)

        # Cache should have populated open dict
        assert "test/model" in cache.open
        assert cache.open["test/model"] is True

    def test_loads_multiple_models(self, tmp_path: Path) -> None:
        """Should load records from multiple model subdirectories.

        Args:
            tmp_path:
                Temporary directory for files created by the test.
        """
        model_a_dir = tmp_path / "model_a"
        model_b_dir = tmp_path / "model_b"
        model_a_dir.mkdir()
        model_b_dir.mkdir()

        record_a = _make_eee_record(
            model_id="model/a", model_name="model/a", open_license=True
        )
        record_b = _make_eee_record(
            model_id="model/b", model_name="model/b", commercially_licensed=True
        )

        (model_a_dir / "ds__test__zeroshot.json").write_text(json.dumps(record_a))
        (model_b_dir / "ds__test__zeroshot.json").write_text(json.dumps(record_b))

        cache = Cache.from_results_dir(results_dir=tmp_path)

        assert "model/a" in cache.open
        assert cache.open["model/a"] is True
        assert "model/b" in cache.commercially_licensed
        assert cache.commercially_licensed["model/b"] is True

    @pytest.mark.parametrize("values", [(False, "true"), ("false", True)])
    def test_merge_evidence_is_monotonic_across_record_order(
        self, tmp_path: Path, values: tuple[object, object]
    ) -> None:
        """Positive merge evidence wins over stale negative records."""
        model_dir = tmp_path / "test_model"
        model_dir.mkdir()
        for index, value in enumerate(values):
            record = _make_eee_record(model_id="test/model", model_name="test/model")
            record["model_info"]["additional_details"]["merge"] = value
            (model_dir / f"ds{index}__test__zeroshot.json").write_text(
                json.dumps(record)
            )
        cache = Cache.from_results_dir(results_dir=tmp_path)
        assert cache.merge["test/model"] is True

    def test_null_release_date_does_not_shadow_known_one(self, tmp_path: Path) -> None:
        """A stored null must not outweigh a date recorded elsewhere.

        Records written before the Hub lookup was working carry an explicit
        null; whichever record happens to be read last used to decide the
        answer for the whole model.

        Args:
            tmp_path:
                Temporary directory for files created by the test.
        """
        model_dir = tmp_path / "test_model"
        model_dir.mkdir()
        dated = _make_eee_record(model_id="test/model", model_name="test/model")
        dated["model_info"]["additional_details"]["release_date"] = "2024-02-03"
        undated = _make_eee_record(model_id="test/model", model_name="test/model")
        undated["model_info"]["additional_details"]["release_date"] = None
        (model_dir / "a__test__zeroshot.json").write_text(json.dumps(dated))
        (model_dir / "b__test__zeroshot.json").write_text(json.dumps(undated))

        cache = Cache.from_results_dir(results_dir=tmp_path)

        assert cache.release_date["test/model"] == "2024-02-03"

    def test_preserves_metadata_fields(self, tmp_path: Path) -> None:
        """Should preserve metadata fields in model_info.additional_details.

        Args:
            tmp_path:
                Temporary directory for files created by the test.
        """
        model_dir = tmp_path / "test_model"
        model_dir.mkdir()

        record = _make_eee_record(
            model_id="test/model",
            model_name="test/model",
            commercially_licensed=True,
            open_license=True,
            trained_from_scratch=False,
            model_url="https://example.com/model",
        )
        json_file = model_dir / "dataset1__test__zeroshot.json"
        json_file.write_text(json.dumps(record))

        cache = Cache.from_results_dir(results_dir=tmp_path)

        assert cache.commercially_licensed.get("test/model") is True
        assert cache.open.get("test/model") is True
        assert cache.trained_from_scratch.get("test/model") is False
        assert cache.model_url.get("test/model") == "https://example.com/model"

    def test_preserves_release_date(self, tmp_path: Path) -> None:
        """Release dates are reused instead of repeatedly querying providers.

        Args:
            tmp_path:
                Temporary directory for files created by the test.
        """
        model_dir = tmp_path / "test_model"
        model_dir.mkdir()
        record = _make_eee_record(model_id="test/model", model_name="test/model")
        record["model_info"]["additional_details"]["release_date"] = "2024-02-03"
        (model_dir / "ds__test__zeroshot.json").write_text(json.dumps(record))

        cache = Cache.from_results_dir(results_dir=tmp_path)

        assert cache.release_date["test/model"] == "2024-02-03"

    def test_raises_on_nonexistent_directory(self) -> None:
        """Should raise FileNotFoundError for nonexistent directory."""
        with pytest.raises(FileNotFoundError, match="Results directory"):
            Cache.from_results_dir(results_dir=Path("/nonexistent/path"))

    def test_unknown_release_date_leaves_model_uncached(self, tmp_path: Path) -> None:
        """A model whose only dates are nulls stays out of the cache.

        The cache doubles as a "already asked" marker, so seeding it with nulls
        makes every later run skip the lookup and permanently freeze the model
        at "unknown".

        Args:
            tmp_path:
                Temporary directory for files created by the test.
        """
        model_dir = tmp_path / "test_model"
        model_dir.mkdir()
        record = _make_eee_record(model_id="test/model", model_name="test/model")
        record["model_info"]["additional_details"]["release_date"] = None
        (model_dir / "ds__test__zeroshot.json").write_text(json.dumps(record))

        cache = Cache.from_results_dir(results_dir=tmp_path)

        assert "test/model" not in cache.release_date


def _make_eee_record(
    model_id: str = "test/model",
    model_name: str | None = None,
    dataset: str = "dataset1",
    validation_split: bool | None = False,
    few_shot: bool | None = False,
    commercially_licensed: bool | None = None,
    open_license: bool | None = None,
    trained_from_scratch: bool | None = None,
    model_url: str | None = None,
) -> dict:
    """Helper to create a valid EEE-format record for cache testing.

    Args:
        model_id (optional):
            Model identifier. Defaults to "test/model".
        model_name (optional):
            Model name (defaults to model_id). Defaults to None.
        dataset (optional):
            Dataset name. Defaults to "dataset1".
        validation_split (optional):
            Validation split flag. Defaults to False.
        few_shot (optional):
            Few-shot flag. Defaults to False.
        commercially_licensed (optional):
            Whether commercially licensed. Defaults to None.
        open_license (optional):
            Whether open license. Defaults to None.
        trained_from_scratch (optional):
            Whether trained from scratch. Defaults to None.
        model_url (optional):
            Model URL. Defaults to None.

    Returns:
        A valid EEE-format record dict.
    """
    if model_name is None:
        model_name = model_id
    record = {
        "schema_version": "1.0",
        "model_info": {"id": model_id, "name": model_name, "additional_details": {}},
        "eval_library": {
            "additional_details": {
                "dataset": dataset,
                "validation_split": validation_split,
                "few_shot": few_shot,
            }
        },
        "retrieved_timestamp": "100",
        "evaluation_results": [{"label": "pass", "score": 0.5}],
    }

    # Add metadata fields if provided
    has_metadata = any(
        v is not None
        for v in [commercially_licensed, open_license, trained_from_scratch, model_url]
    )
    if has_metadata:
        additional = {}
        if commercially_licensed is not None:
            additional["commercially_licensed"] = commercially_licensed
        if open_license is not None:
            additional["open"] = open_license
        if trained_from_scratch is not None:
            additional["trained_from_scratch"] = trained_from_scratch
        if model_url is not None:
            additional["model_url"] = model_url
        record["model_info"]["additional_details"] = additional

    return record
