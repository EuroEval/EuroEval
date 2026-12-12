"""Tests for the `leaderboards.model_metadata` module.

These tests verify that model metadata lookups correctly handle validation
and zero-shot suffixes (e.g., ``(val)``, ``(zero-shot)``) by normalising them
to the base model ID before cache operations.

Also tests that cached open metadata (including False) is preserved without
unnecessary Hugging Face API calls.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import httpx
import pytest
from huggingface_hub.errors import (
    GatedRepoError,
    HFValidationError,
    RepositoryNotFoundError,
)

from leaderboards import model_metadata
from leaderboards.cache import Cache, _is_hf_url_for_model
from leaderboards.constants import TRAINED_FROM_SCRATCH_PATTERNS
from leaderboards.model_metadata import (
    add_missing_entries,
    is_commercially_licensed,
    is_merge,
    is_open,
    is_trained_from_scratch,
)
from leaderboards.score_extraction import extract_model_metadata


class TestCachePriority:
    """Tests for cache priority in is_open().

    These tests ensure that:
    1. Cached open values (True and False) are returned without HF API calls.
    2. Base-model cache broadening does not propagate values across variants.
    3. Non-HF/nonexistent model false remains false.
    4. Cached False is preserved, not automatically repaired.
    """

    def test_add_missing_entries_preserves_existing_open_false(self) -> None:
        """add_missing_entries should preserve existing open=False, not recheck."""
        # Record with existing open=False and HF URL
        # Pre-populate other fields to avoid interactive prompts
        record = {
            "model_info": {
                "name": "Qwen/Qwen3-32B",
                "additional_details": {
                    "open": False,
                    "model_url": "https://hf.co/Qwen/Qwen3-32B",
                    "generative_type": "base",
                    "merge": False,
                    "commercially_licensed": False,
                    "trained_from_scratch": False,
                    "release_date": "2025-04-29",
                },
            },
            "generative": True,
            "eval_library": {
                "additional_details": {"validation_split": False, "few_shot": True}
            },
        }
        cache = Cache(merge={"Qwen/Qwen3-32B": True})

        with patch("leaderboards.model_metadata.HfApi") as mock_hf_api_class:
            result = add_missing_entries(
                record=record,
                trained_from_scratch_patterns=TRAINED_FROM_SCRATCH_PATTERNS,
                cache=cache,
            )

            # open should remain False, no HF call
            assert result["model_info"]["additional_details"]["open"] is False
            mock_hf_api_class.assert_not_called()

    def test_add_missing_entries_preserves_existing_open_false_with_param_suffix(
        self,
    ) -> None:
        """add_missing_entries preserves existing open=False with param suffix."""
        # Record with existing open=False, HF URL, and parameterised model ID
        # Pre-populate other fields to avoid interactive prompts
        record = {
            "model_info": {
                "name": "Qwen/Qwen3-32B#no-thinking",
                "additional_details": {
                    "open": False,
                    "model_url": "https://hf.co/Qwen/Qwen3-32B",
                    "generative_type": "base",
                    "merge": False,
                    "commercially_licensed": False,
                    "trained_from_scratch": False,
                    "release_date": "2025-04-29",
                },
            },
            "generative": True,
            "eval_library": {
                "additional_details": {"validation_split": False, "few_shot": True}
            },
        }
        cache = Cache(merge={"Qwen/Qwen3-32B": True})

        with patch("leaderboards.model_metadata.HfApi") as mock_hf_api_class:
            result = add_missing_entries(
                record=record,
                trained_from_scratch_patterns=TRAINED_FROM_SCRATCH_PATTERNS,
                cache=cache,
            )

            # open should remain False, no HF call
            assert result["model_info"]["additional_details"]["open"] is False
            mock_hf_api_class.assert_not_called()

    @patch("leaderboards.model_metadata.HfApi")
    def test_add_missing_entries_preserves_non_hf_false(
        self, mock_hf_api_class: MagicMock
    ) -> None:
        """add_missing_entries should preserve open=False for non-HF models.

        Args:
            mock_hf_api_class:
                Mock hf api class supplied to the test.
        """
        mock_api = MagicMock()
        mock_hf_api_class.return_value = mock_api
        # Model does NOT exist on HF
        mock_response = Mock()
        mock_response.status_code = 404
        mock_response.headers = {}
        mock_response.text = "Not Found"
        mock_response.request = Mock()
        mock_response.request.url = "https://huggingface.co/api/models/fake"
        mock_api.model_info.side_effect = RepositoryNotFoundError(
            "Repository Not Found", response=mock_response
        )

        # Record with open=False and non-HF URL
        # Pre-populate to avoid interactive prompts
        record = {
            "model_info": {
                "name": "openai/gpt-4",
                "additional_details": {
                    "open": False,
                    "model_url": "https://openai.com/gpt-4",
                    "generative_type": "base",
                    "merge": False,
                    "commercially_licensed": False,
                    "trained_from_scratch": False,
                },
            },
            "generative": True,
            "eval_library": {
                "additional_details": {"validation_split": False, "few_shot": True}
            },
        }
        cache = Cache()

        result = add_missing_entries(
            record=record,
            trained_from_scratch_patterns=TRAINED_FROM_SCRATCH_PATTERNS,
            cache=cache,
        )

        # open should remain False (non-HF URL)
        assert result["model_info"]["additional_details"]["open"] is False

    @patch("leaderboards.model_metadata.HfApi")
    def test_base_model_broadening_does_not_propagate_false(
        self, mock_hf_api_class: MagicMock
    ) -> None:
        """Cached false for Qwen/Qwen3-0.6B should not affect Qwen/Qwen3-32B.

        This tests that prefix broadening is NOT used for openness, preventing
        propagation of stale values across unrelated model variants.
        HF lookup should succeed for Qwen3-32B and return True.

        Args:
            mock_hf_api_class:
                Mock hf api class supplied to the test.
        """
        mock_api = MagicMock()
        mock_hf_api_class.return_value = mock_api
        # Model exists on HF (no exception raised)
        mock_api.model_info.return_value = MagicMock()

        cache = Cache()
        # Cache False for a different Qwen3 variant
        cache.open["Qwen/Qwen3-0.6B"] = False

        # Record for Qwen3-32B (no HF URL, not in cache)
        record = {
            "model_info": {"name": "Qwen/Qwen3-32B", "additional_details": {}},
            "generative": True,
        }

        # Should do HF lookup (not use cached False from Qwen/Qwen3-0.6B)
        result = is_open(record=record, cache=cache)

        # Result is True because HF lookup succeeds
        assert result is True
        # Verify model_info was called with the exact repo_id
        mock_api.model_info.assert_called_once_with(repo_id="Qwen/Qwen3-32B")
        # Verify that Qwen/Qwen3-32B now has its own cache entry (not inherited)
        assert "Qwen/Qwen3-32B" in cache.open
        assert cache.open["Qwen/Qwen3-32B"] is True
        # Verify Qwen/Qwen3-0.6B cache is still there unchanged
        assert cache.open["Qwen/Qwen3-0.6B"] is False

    def test_cache_from_records_caches_false_with_hf_url(self) -> None:
        """Cache._from_records() should cache open=False even when HF URL exists."""
        # Create a record with open=False and HF URL
        record: dict[str, object] = {
            "model_info": {
                "name": "org/repo",
                "additional_details": {
                    "open": False,
                    "model_url": "https://hf.co/org/repo",
                },
            },
            "generative": True,
        }

        cache = Cache._from_records(records=[record], desc="Test")

        # Should cache False even with HF URL (cache priority)
        assert cache.open["org/repo"] is False

    def test_cache_from_records_caches_false_without_hf_url(self) -> None:
        """Cache._from_records() should cache open=False when no HF URL."""
        # Create a record with open=False and no model_url
        record: dict[str, object] = {
            "model_info": {
                "name": "openai/gpt-4",
                "additional_details": {"open": False},
            },
            "generative": True,
        }

        cache = Cache._from_records(records=[record], desc="Test")

        # Should cache False because there's no HF URL
        assert cache.open["openai/gpt-4"] is False

    def test_cache_from_records_caches_true_with_hf_url(self) -> None:
        """Cache._from_records() should cache open=True even with HF URL."""
        # Create a record with open=True and HF URL
        record: dict[str, object] = {
            "model_info": {
                "name": "org/repo",
                "additional_details": {
                    "open": True,
                    "model_url": "https://hf.co/org/repo",
                },
            },
            "generative": True,
        }

        cache = Cache._from_records(records=[record], desc="Test")

        # Should cache True
        assert cache.open["org/repo"] is True

    def test_cached_false_is_preserved_without_hf_call(self) -> None:
        """Cached open=False is returned without HF API call."""
        # Record with open=False and HF URL
        record = {
            "model_info": {
                "name": "Qwen/Qwen3-32B#no-thinking",
                "additional_details": {
                    "open": False,
                    "model_url": "https://hf.co/Qwen/Qwen3-32B",
                },
            },
            "generative": True,
        }
        cache = Cache()
        # Pre-populate cache with False value
        # Note: split_model_id() strips '#no-thinking', so cache key is 'Qwen/Qwen3-32B'
        cache.open["Qwen/Qwen3-32B"] = False

        with patch("leaderboards.model_metadata.HfApi") as mock_hf_api_class:
            result = is_open(record=record, cache=cache)

            # Cached False is returned, no HF call
            assert result is False
            assert cache.open["Qwen/Qwen3-32B"] is False
            mock_hf_api_class.assert_not_called()

    @patch("leaderboards.model_metadata.HfApi")
    def test_cached_true_is_trusted(self, mock_hf_api_class: MagicMock) -> None:
        """Cached open=True should be returned without HF lookup.

        Args:
            mock_hf_api_class:
                Mock hf api class supplied to the test.
        """
        cache = Cache()
        # split_model_id() strips '#no-thinking', so cache key is 'Qwen/Qwen3-32B'
        cache.open["Qwen/Qwen3-32B"] = True

        record = {
            "model_info": {
                "name": "Qwen/Qwen3-32B#no-thinking",
                "additional_details": {},
            },
            "generative": True,
        }

        result = is_open(record=record, cache=cache)

        assert result is True
        # Verify HF API was NOT called (cached True is trusted)
        mock_hf_api_class.assert_not_called()

    def test_is_hf_url_for_model_detects_hf_urls(self) -> None:
        """Test the _is_hf_url_for_model helper function."""
        assert (
            _is_hf_url_for_model("https://hf.co/Qwen/Qwen3-32B", "Qwen/Qwen3-32B")
            is True
        )
        assert (
            _is_hf_url_for_model(
                "https://huggingface.co/Qwen/Qwen3-32B", "Qwen/Qwen3-32B"
            )
            is True
        )
        assert (
            _is_hf_url_for_model(
                "https://hf.co/meta-llama/Llama-3.1-8B", "Qwen/Qwen3-32B"
            )
            is False
        )
        assert _is_hf_url_for_model("https://openai.com/gpt-4", "openai/gpt-4") is False
        assert (
            _is_hf_url_for_model("https://api.openai.com/gpt-4", "openai/gpt-4")
            is False
        )
        # Boundary test: repo2 should NOT match repo
        assert _is_hf_url_for_model("https://hf.co/org/repo2", "org/repo") is False
        assert (
            _is_hf_url_for_model("https://huggingface.co/org/repo2", "org/repo")
            is False
        )
        # But exact match should work
        assert _is_hf_url_for_model("https://hf.co/org/repo", "org/repo") is True

    @patch("leaderboards.model_metadata.HfApi")
    def test_non_hf_model_false_remains_false(
        self, mock_hf_api_class: MagicMock
    ) -> None:
        """Non-HF/nonexistent model should remain False.

        Args:
            mock_hf_api_class:
                Mock hf api class supplied to the test.
        """
        mock_api = MagicMock()
        mock_hf_api_class.return_value = mock_api
        # Model does NOT exist on HF (RepositoryNotFoundError raised)
        mock_response = Mock()
        mock_response.status_code = 404
        mock_response.headers = {}
        mock_response.text = "Not Found"
        mock_response.request = Mock()
        mock_response.request.url = "https://huggingface.co/api/models/fake"
        mock_api.model_info.side_effect = RepositoryNotFoundError(
            "Repository Not Found", response=mock_response
        )

        record = {
            "model_info": {"name": "openai/gpt-4", "additional_details": {}},
            "generative": True,
        }
        cache = Cache()

        result = is_open(record=record, cache=cache)

        assert result is False
        assert cache.open["openai/gpt-4"] is False


class TestCommercialLicenceInference:
    """Tests for best-effort commercial licence inference from HF model info."""

    @patch("leaderboards.model_metadata.HfApi")
    def test_error_result_is_cached_to_avoid_repeated_failures(
        self, mock_hf_api_class: MagicMock
    ) -> None:
        """HF lookup errors should be cached to avoid repeated API calls.

        After an error, the user is prompted. Their answer is cached, so
        subsequent calls don't re-prompt or re-try the HF API.

        Args:
            mock_hf_api_class:
                Mock hf api class supplied to the test.
        """
        mock_api = MagicMock()
        mock_hf_api_class.return_value = mock_api
        mock_api.model_info.side_effect = httpx.ConnectError("Connection failed")

        record = _record(model_name="org/error-model")
        cache = Cache()

        # First call - should try HF API and fail, then prompt
        with patch("leaderboards.model_metadata.input", return_value="y") as mock_input:
            result1 = is_commercially_licensed(record=record, cache=cache)
        assert result1 is True
        assert mock_api.model_info.call_count == 1
        assert mock_input.call_count == 1

        # Second call - should use cached user decision, no HF lookup or prompt
        with patch("leaderboards.model_metadata.input", return_value="n") as mock_input:
            result2 = is_commercially_licensed(record=record, cache=cache)
        assert result2 is True  # Cached from first call
        assert mock_api.model_info.call_count == 1  # Not called again
        assert mock_input.call_count == 0  # Not prompted again

    @patch("leaderboards.model_metadata.HfApi")
    def test_gated_repo_error_falls_through_to_prompt(
        self, mock_hf_api_class: MagicMock
    ) -> None:
        """GatedRepoError should fall through to prompt, not crash.

        Args:
            mock_hf_api_class:
                Mock hf api class supplied to the test.
        """
        mock_api = MagicMock()
        mock_hf_api_class.return_value = mock_api

        # GatedRepoError requires a response object
        mock_response = Mock()
        mock_response.status_code = 403
        mock_response.headers = {}
        mock_response.text = "Gated"
        mock_response.request = Mock()
        mock_response.request.url = "https://huggingface.co/api/models/fake"

        mock_api.model_info.side_effect = GatedRepoError(
            "Gated repo", response=mock_response
        )

        record = _record(model_name="meta-llama/Llama-2-7b")
        cache = Cache()

        with patch("leaderboards.model_metadata.input", return_value="y"):
            result = is_commercially_licensed(record=record, cache=cache)

        assert result is True

    @patch("leaderboards.model_metadata.HfApi")
    def test_hf_repository_not_found_falls_through_to_prompt(
        self, mock_hf_api_class: MagicMock
    ) -> None:
        """RepositoryNotFoundError should fall through to prompt, not crash.

        Args:
            mock_hf_api_class:
                Mock hf api class supplied to the test.
        """
        mock_api = MagicMock()
        mock_hf_api_class.return_value = mock_api

        # RepositoryNotFoundError requires a response object
        mock_response = Mock()
        mock_response.status_code = 404
        mock_response.headers = {}
        mock_response.text = "Not found"
        mock_response.request = Mock()
        mock_response.request.url = "https://huggingface.co/api/models/fake"

        mock_api.model_info.side_effect = RepositoryNotFoundError(
            "Model not found", response=mock_response
        )

        record = _record(model_name="unknown-org/unknown-model")
        cache = Cache()

        with patch("leaderboards.model_metadata.input", return_value="y"):
            result = is_commercially_licensed(record=record, cache=cache)

        assert result is True
        mock_api.model_info.assert_called_once_with(repo_id="unknown-org/unknown-model")

    @patch("leaderboards.model_metadata.HfApi")
    def test_httpx_error_falls_through_to_prompt(
        self, mock_hf_api_class: MagicMock
    ) -> None:
        """Httpx errors should fall through to prompt, not crash.

        Args:
            mock_hf_api_class:
                Mock hf api class supplied to the test.
        """
        mock_api = MagicMock()
        mock_hf_api_class.return_value = mock_api
        mock_api.model_info.side_effect = httpx.ConnectError("Connection failed")

        record = _record(model_name="org/httpx-error-model")
        cache = Cache()

        with patch("leaderboards.model_metadata.input", return_value="n"):
            result = is_commercially_licensed(record=record, cache=cache)

        assert result is False

    @patch("leaderboards.model_metadata.HfApi")
    def test_licence_lookup_is_cached(self, mock_hf_api_class: MagicMock) -> None:
        """HF licence lookup should be cached to avoid repeated API calls.

        Args:
            mock_hf_api_class:
                Mock hf api class supplied to the test.
        """
        mock_api = MagicMock()
        mock_hf_api_class.return_value = mock_api
        mock_model_info = MagicMock()
        mock_model_info.tags = ["license:mit"]
        mock_api.model_info.return_value = mock_model_info

        record = _record(model_name="BAAI/bge-m3")
        cache = Cache()

        # First call - should call HF API
        result1 = is_commercially_licensed(record=record, cache=cache)
        assert result1 is True
        assert mock_api.model_info.call_count == 1

        # Second call with same model - should use cache
        result2 = is_commercially_licensed(record=record, cache=cache)
        assert result2 is True
        assert mock_api.model_info.call_count == 1  # Not called again

    @patch("leaderboards.model_metadata.HfApi")
    def test_no_licence_tag_falls_through_to_prompt(
        self, mock_hf_api_class: MagicMock
    ) -> None:
        """Model without licence tag should fall through to prompt.

        Args:
            mock_hf_api_class:
                Mock hf api class supplied to the test.
        """
        mock_api = MagicMock()
        mock_hf_api_class.return_value = mock_api
        mock_model_info = MagicMock()
        mock_model_info.tags = ["transformers", "safetensors"]  # No licence tag
        mock_api.model_info.return_value = mock_model_info

        record = _record(model_name="org/model-no-licence")
        cache = Cache()

        with patch("leaderboards.model_metadata.input", return_value="y"):
            result = is_commercially_licensed(record=record, cache=cache)

        assert result is True

    @patch("leaderboards.model_metadata.HfApi")
    def test_non_permissive_licence_falls_through_to_prompt(
        self, mock_hf_api_class: MagicMock
    ) -> None:
        """Non-permissive licence (e.g. llama-3) should fall through to prompt.

        Args:
            mock_hf_api_class:
                Mock hf api class supplied to the test.
        """
        mock_api = MagicMock()
        mock_hf_api_class.return_value = mock_api
        mock_model_info = MagicMock()
        mock_model_info.tags = ["license:llama-3"]
        mock_api.model_info.return_value = mock_model_info

        record = _record(model_name="meta-llama/Llama-3")
        cache = Cache()

        # Patch input to return "n" (not commercially licensed)
        with patch("leaderboards.model_metadata.input", return_value="n"):
            result = is_commercially_licensed(record=record, cache=cache)

        assert result is False
        assert cache.commercially_licensed["meta-llama/Llama-3"] is False

    @patch("leaderboards.model_metadata.HfApi")
    def test_permissive_licence_inferred_without_prompt(
        self, mock_hf_api_class: MagicMock
    ) -> None:
        """Model with permissive licence (e.g. MIT) returns True without input().

        Regression test: BAAI/bge-m3 with licence:mit should not prompt.

        Args:
            mock_hf_api_class:
                Mock hf api class supplied to the test.
        """
        mock_api = MagicMock()
        mock_hf_api_class.return_value = mock_api

        # Mock model_info to return MIT licence
        mock_model_info = MagicMock()
        mock_model_info.tags = ["transformers", "license:mit", "safetensors"]
        mock_api.model_info.return_value = mock_model_info

        # Record for BAAI/bge-m3-like model
        record = _record(model_name="BAAI/bge-m3")
        cache = Cache()

        # Should return True without calling input()
        result = is_commercially_licensed(record=record, cache=cache)

        assert result is True
        assert cache.commercially_licensed["BAAI/bge-m3"] is True
        mock_api.model_info.assert_called_once_with(repo_id="BAAI/bge-m3")

    @patch("leaderboards.model_metadata.HfApi")
    def test_permissive_licence_variants(self, mock_hf_api_class: MagicMock) -> None:
        """Various permissive licences (apache-2.0, BSD, etc.) infer True.

        Args:
            mock_hf_api_class:
                Mock hf api class supplied to the test.
        """
        mock_api = MagicMock()
        mock_hf_api_class.return_value = mock_api
        mock_model_info = MagicMock()
        mock_model_info.tags = ["license:apache-2.0"]
        mock_api.model_info.return_value = mock_model_info

        record = _record(model_name="org/apache-model")
        cache = Cache()

        result = is_commercially_licensed(record=record, cache=cache)

        assert result is True


def _record(model_name: str, generative: bool = True) -> dict:
    """Create a minimal record for testing.

    Args:
        model_name:
            The model name for the record.
        generative (optional):
            Whether the model is generative. Defaults to True.

    Returns:
        A minimal record dictionary.
    """
    return {
        "model_info": {"name": model_name, "additional_details": {}},
        "generative": generative,
    }


class TestRemoveModelResults:
    """Tests for the _remove_model_results function."""

    def test_deletes_directory_with_slashes_in_model_id(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Test deletion works correctly with model IDs containing slashes.

        Args:
            monkeypatch:
                Pytest fixture for replacing dependencies during the test.
            tmp_path:
                Temporary directory for files created by the test.
        """
        monkeypatch.setattr(model_metadata, "RESULTS_DIR", tmp_path)

        # Create a model directory (slashes are sanitised to underscores)
        model_dir = tmp_path / "org_Qwen3-0.6B"
        model_dir.mkdir(parents=True)
        (model_dir / "mmlu__test__zeroshot.json").write_text("{}", encoding="utf-8")

        model_metadata._remove_model_results(model_id="org/Qwen3-0.6B")

        assert not model_dir.exists()

    def test_deletes_model_directory(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Test that _remove_model_results deletes the model's subdirectory.

        Args:
            monkeypatch:
                Pytest fixture for replacing dependencies during the test.
            tmp_path:
                Temporary directory for files created by the test.
        """
        monkeypatch.setattr(model_metadata, "RESULTS_DIR", tmp_path)

        # Create a model directory with result files
        model_dir = tmp_path / "org_model"
        model_dir.mkdir(parents=True)
        (model_dir / "mmlu__test__zeroshot.json").write_text("{}", encoding="utf-8")
        (model_dir / "mmlu__test__fewshot.json").write_text("{}", encoding="utf-8")

        assert model_dir.exists()
        assert len(list(model_dir.iterdir())) == 2

        model_metadata._remove_model_results(model_id="org/model")

        # Directory should be deleted
        assert not model_dir.exists()

    def test_no_error_if_directory_does_not_exist(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Test that _remove_model_results does not raise if directory doesn't exist.

        Args:
            monkeypatch:
                Pytest fixture for replacing dependencies during the test.
            tmp_path:
                Temporary directory for files created by the test.
        """
        monkeypatch.setattr(model_metadata, "RESULTS_DIR", tmp_path)

        # Should not raise
        model_metadata._remove_model_results(model_id="nonexistent/model")

        # Directory should still not exist
        assert not (tmp_path / "nonexistent_model").exists()


class TestTrainedFromScratchPatterns:
    """Tests for trained_from_scratch pattern matching with suffixes."""

    def test_pattern_matching_strips_suffix_first(self) -> None:
        """Pattern matching should happen on normalised model ID.

        This ensures that patterns like ``^fresh/.*`` match even when the
        record has a (val) suffix.
        """
        cache = Cache()
        # Pattern for "fresh" models
        patterns = [re.compile(r"^fresh/.*")]

        record = _record(model_name="fresh/my-custom-model (val)")
        result = is_trained_from_scratch(
            record=record, trained_from_scratch_patterns=patterns, cache=cache
        )

        # Should match the pattern and return True without prompting
        assert result is True

    def test_pre_existing_curated_patterns_still_match(self) -> None:
        """Regression test: pre-existing curated patterns must be preserved.

        This ensures that curated metadata patterns (e.g. Qwen, Google, Meta)
        were not accidentally removed. The reviewer objected only to newly
        invented inference rules, not to deleting existing curated patterns.
        """
        cache = Cache()

        # Test a pre-existing curated family (Qwen)
        record_qwen = _record(model_name="Qwen/Qwen3.6-27B-FP8")
        result_qwen = is_trained_from_scratch(
            record=record_qwen,
            trained_from_scratch_patterns=TRAINED_FROM_SCRATCH_PATTERNS,
            cache=cache,
        )
        assert result_qwen is True, "Qwen models should match curated patterns"

        # Test GLM explicit patterns
        record_glm_zai = _record(model_name="zai-org/GLM-Edge-1.5B")
        result_glm_zai = is_trained_from_scratch(
            record=record_glm_zai,
            trained_from_scratch_patterns=TRAINED_FROM_SCRATCH_PATTERNS,
            cache=cache,
        )
        assert result_glm_zai is True, "zai-org/GLM should match explicit pattern"

        record_glm_gadfly = _record(model_name="GadflyII/GLM-4-9B-Base")
        result_glm_gadfly = is_trained_from_scratch(
            record=record_glm_gadfly,
            trained_from_scratch_patterns=TRAINED_FROM_SCRATCH_PATTERNS,
            cache=cache,
        )
        assert result_glm_gadfly is True, "GadflyII/GLM should match explicit pattern"

        # Test other pre-existing curated families
        record_google = _record(model_name="google/gemma-2b")
        result_google = is_trained_from_scratch(
            record=record_google,
            trained_from_scratch_patterns=TRAINED_FROM_SCRATCH_PATTERNS,
            cache=cache,
        )
        assert result_google is True, "google models should match curated patterns"

        record_meta = _record(model_name="meta-llama/Llama-3.2-1B")
        result_meta = is_trained_from_scratch(
            record=record_meta,
            trained_from_scratch_patterns=TRAINED_FROM_SCRATCH_PATTERNS,
            cache=cache,
        )
        assert result_meta is True, "meta-llama models should match curated patterns"


class TestValSuffixMetadataLookup:
    """Tests that validation/zero-shot suffixes do not break metadata lookups."""

    @patch("leaderboards.model_metadata.HfApi")
    def test_add_missing_entries_repairs_cached_false_merge_from_hub_tags(
        self, mock_hf_api_class: MagicMock
    ) -> None:
        """Repair stale false status using current Hub merge evidence."""
        record = _record(model_name="example/merged-model")
        record["model_info"]["additional_details"].update(
            {
                "generative_type": "base",
                "commercially_licensed": False,
                "open": True,
                "trained_from_scratch": False,
                "model_url": "https://hf.co/example/merged-model",
                "release_date": "2025-01-01",
            }
        )
        record["model_info"]["additional_details"]["merge"] = False
        cache = Cache(merge={"example/merged-model": False})
        mock_hf_api_class.return_value.model_info.return_value.tags = ["mergekit"]

        result = add_missing_entries(
            record=record, trained_from_scratch_patterns=[], cache=cache
        )

        assert result["model_info"]["additional_details"]["merge"] is True

    def test_cached_positive_parent_survives_unavailable_lookup(self) -> None:
        """A known merge ancestor remains positive even if its Hub lookup fails."""
        api = MagicMock()
        api.model_info.side_effect = [
            SimpleNamespace(
                tags=[],
                card_data=SimpleNamespace(
                    base_model="example/known", base_model_relation="fine-tune"
                ),
            ),
            HFValidationError("missing"),
        ]
        cache = Cache(merge={"example/known": True})
        with patch("leaderboards.model_metadata.HfApi", return_value=api):
            assert is_merge(record=_record(model_name="example/child"), cache=cache)
        assert cache.merge["example/child"] is True

    def test_combined_zero_shot_val_suffix(self) -> None:
        """Combined (zero-shot, val) suffix should also normalise correctly."""
        cache = Cache()
        cache.commercially_licensed["Qwen/Qwen2.5-72B-Instruct"] = True

        record = _record(model_name="Qwen/Qwen2.5-72B-Instruct (zero-shot, val)")
        result = is_commercially_licensed(record=record, cache=cache)

        assert result is True

    @pytest.mark.parametrize("base_model", ["Qwen/Qwen3.5-0.8B", ["Qwen/Qwen3.5-0.8B"]])
    @patch("leaderboards.model_metadata.HfApi")
    def test_declared_base_model_infers_fine_tuned_without_prompt(
        self, mock_hf_api_class: MagicMock, base_model: str | list[str]
    ) -> None:
        """Infer fine-tuning from Hugging Face card lineage."""
        api = mock_hf_api_class.return_value
        api.model_info.return_value.card_data.base_model = base_model
        cache = Cache()
        record = _record(model_name="kurakurai/Luth-2-0.8B")

        result = is_trained_from_scratch(
            record=record, trained_from_scratch_patterns=[], cache=cache
        )

        assert result is False
        assert cache.trained_from_scratch["kurakurai/Luth-2-0.8B"] is False

    @pytest.mark.parametrize("evidence", ["relation", "prefix"])
    def test_direct_and_ancestor_merge_evidence(self, evidence: str) -> None:
        """Card relation and base_model merge tags both signal merge lineage."""
        tags = ["base_model:merge:example/base"] if evidence == "prefix" else []
        relation = "merge" if evidence == "relation" else "fine-tune"
        api = MagicMock()
        api.model_info.return_value = SimpleNamespace(
            tags=tags,
            card_data=SimpleNamespace(base_model=None, base_model_relation=relation),
        )
        with patch("leaderboards.model_metadata.HfApi", return_value=api):
            assert is_merge(record=_record(model_name="example/model"), cache=Cache())
        api.model_info.assert_called_once_with(repo_id="example/model")

    def test_is_commercially_licensed_uses_base_model_cache(self) -> None:
        """A model with (val) suffix should use cached metadata from base model.

        Regression test for issue where ``Qwen/Qwen3.6-27B-FP8 (val)`` was
        treated as an invalid HF repo and metadata defaulted to false instead
        of using the cached value for ``Qwen/Qwen3.6-27B-FP8``.
        """
        cache = Cache()
        # Pre-populate cache with base model metadata
        cache.commercially_licensed["Qwen/Qwen3.6-27B-FP8"] = True

        # Record with (val) suffix should use the base model's cached value
        record = _record(model_name="Qwen/Qwen3.6-27B-FP8 (val)")
        result = is_commercially_licensed(record=record, cache=cache)

        assert result is True
        # The cache key should be the normalised model ID, not the suffixed one
        assert "Qwen/Qwen3.6-27B-FP8" in cache.commercially_licensed

    @patch("leaderboards.model_metadata.HfApi")
    def test_is_merge_looks_up_base_model_on_hf(
        self, mock_hf_api_class: MagicMock
    ) -> None:
        """HfApi.model_info should be called with base model ID, not suffixed one.

        This test verifies that when metadata isn't cached, the HF API is called
        with the normalised model ID (without suffix) rather than the raw ID.

        Args:
            mock_hf_api_class:
                Mock hf api class supplied to the test.
        """
        cache = Cache()
        mock_api = MagicMock()
        mock_hf_api_class.return_value = mock_api

        # Model info with merge tags
        mock_model_info = MagicMock()
        mock_model_info.tags = ["merge", "mergekit"]
        mock_api.model_info.return_value = mock_model_info

        # Record with (val) suffix
        record = _record(model_name="openchat/openchat-3.5-1210 (val)")

        result = is_merge(record=record, cache=cache)

        # Should return True (has merge tag)
        assert result is True
        # HfApi.model_info should have been called with base model ID
        mock_api.model_info.assert_called_once_with(
            repo_id="openchat/openchat-3.5-1210"
        )
        # Cache should store under normalised key
        assert "openchat/openchat-3.5-1210" in cache.merge

    def test_is_merge_uses_base_model_cache(self) -> None:
        """A model with (zero-shot) suffix should use cached merge status."""
        cache = Cache()
        cache.merge["HuggingFaceH4/zephyr-7b-beta"] = False

        record = _record(model_name="HuggingFaceH4/zephyr-7b-beta (zero-shot)")
        result = is_merge(record=record, cache=cache)

        assert result is False

    @patch("leaderboards.model_metadata.HfApi")
    def test_is_open_looks_up_base_model_on_hf(
        self, mock_hf_api_class: MagicMock
    ) -> None:
        """HfApi.model_info should be called with base model ID for openness check.

        Args:
            mock_hf_api_class:
                Mock hf api class supplied to the test.
        """
        cache = Cache()
        mock_api = MagicMock()
        mock_hf_api_class.return_value = mock_api

        # Model exists on HF (no exception raised)
        mock_api.model_info.return_value = MagicMock()

        record = _record(model_name="google/gemma-2-9b (zero-shot, val)")

        result = is_open(record=record, cache=cache)

        assert result is True
        mock_api.model_info.assert_called_once_with(repo_id="google/gemma-2-9b")

    @patch("leaderboards.model_metadata.HfApi")
    def test_is_open_returns_false_for_nonexistent_base_model(
        self, mock_hf_api_class: MagicMock
    ) -> None:
        """Non-existent base model should return False for openness.

        When a model with suffix isn't found on HF (using base ID), it should
        be treated as closed, not raise an error.

        Args:
            mock_hf_api_class:
                Mock hf api class supplied to the test.
        """
        cache = Cache()
        mock_api = MagicMock()
        mock_hf_api_class.return_value = mock_api

        # RepositoryNotFoundError requires a response object
        mock_response = Mock()
        mock_response.status_code = 404
        mock_response.headers = {}
        mock_response.text = "Not found"
        mock_response.request = Mock()
        mock_response.request.url = "https://huggingface.co/api/models/fake"

        mock_api.model_info.side_effect = RepositoryNotFoundError(
            "Model not found", response=mock_response
        )

        record = _record(model_name="unknown-org/unknown-model (val)")

        result = is_open(record=record, cache=cache)

        assert result is False
        mock_api.model_info.assert_called_once_with(repo_id="unknown-org/unknown-model")

    def test_is_open_uses_base_model_cache(self) -> None:
        """A model with (val) suffix should use cached openness from base model."""
        cache = Cache()
        cache.open["meta-llama/Llama-3.1-8B"] = True

        record = _record(model_name="meta-llama/Llama-3.1-8B (val)")
        result = is_open(record=record, cache=cache)

        assert result is True

    @patch("leaderboards.model_metadata.HfApi")
    @patch("leaderboards.model_metadata.input")
    def test_is_trained_from_scratch_does_not_use_hyphen_prefix_cache(
        self, mock_input: MagicMock, mock_api: MagicMock
    ) -> None:
        """A sibling model prefix must not suppress the manual prompt.

        Args:
            mock_input:
                Mock input supplied to the test.
            mock_api:
                Hub adapter returning a model without declared lineage.
        """
        mock_api.return_value.model_info.return_value.card_data = None
        cache = Cache()
        cache.open["openeurollm/oellm-9b-128k-theta32m-v3"] = True
        cache.trained_from_scratch["openeurollm/oellm-1b"] = False
        mock_input.return_value = "y"

        record = _record(model_name="openeurollm/oellm-9b-128k-theta32m-v3")
        result = is_trained_from_scratch(
            record=record, trained_from_scratch_patterns=[], cache=cache
        )

        assert result is True
        mock_input.assert_called_once()
        assert (
            cache.trained_from_scratch["openeurollm/oellm-9b-128k-theta32m-v3"] is True
        )

    def test_is_trained_from_scratch_uses_exact_model_cache(self) -> None:
        """Hyphenated model families must not share scratch-trained status."""
        cache = Cache()
        cache.trained_from_scratch["openeurollm/oellm-1b"] = False
        cache.trained_from_scratch["openeurollm/oellm-9b-128k-theta32m-v3"] = True

        record = _record(model_name="openeurollm/oellm-9b-128k-theta32m-v3")
        result = is_trained_from_scratch(
            record=record, trained_from_scratch_patterns=[], cache=cache
        )

        assert result is True

    def test_is_trained_from_scratch_uses_normalised_model_cache(self) -> None:
        """A model with (val) suffix should use cached scratch-trained status."""
        cache = Cache()
        cache.trained_from_scratch["mistralai/Mistral-7B-v0.1"] = True

        record = _record(model_name="mistralai/Mistral-7B-v0.1 (val)")
        result = is_trained_from_scratch(
            record=record, trained_from_scratch_patterns=[], cache=cache
        )

        assert result is True

    @patch("leaderboards.model_metadata.HfApi")
    def test_merge_detection_ignores_suffix(self, mock_hf_api_class: MagicMock) -> None:
        """Merge detection via HF tags should work regardless of suffix.

        Args:
            mock_hf_api_class:
                Mock hf api class supplied to the test.
        """
        cache = Cache()
        mock_api = MagicMock()
        mock_hf_api_class.return_value = mock_api

        # Model without merge tags
        mock_model_info = MagicMock()
        mock_model_info.tags = ["pytorch", "safetensors"]
        mock_api.model_info.return_value = mock_model_info

        record = _record(model_name="microsoft/Phi-3-mini-4k-instruct (val)")

        result = is_merge(record=record, cache=cache)

        assert result is False
        mock_api.model_info.assert_called_once_with(
            repo_id="microsoft/Phi-3-mini-4k-instruct"
        )

    def test_merge_detection_walks_all_ancestors_and_relations(self) -> None:
        """Merge evidence at any point in model lineage classifies descendants."""
        api = MagicMock()
        infos = {
            "example/descendant": SimpleNamespace(
                tags=[],
                card_data=SimpleNamespace(
                    base_model="example/intermediate", base_model_relation="fine-tune"
                ),
            ),
            "example/intermediate": SimpleNamespace(
                tags=[],
                card_data=SimpleNamespace(
                    base_model="example/merged", base_model_relation="fine-tune"
                ),
            ),
            "example/merged": SimpleNamespace(
                tags=[],
                card_data=SimpleNamespace(base_model=None, base_model_relation="merge"),
            ),
        }
        api.model_info.side_effect = lambda repo_id: infos[repo_id]
        with patch("leaderboards.model_metadata.HfApi", return_value=api):
            assert is_merge(
                record=_record(model_name="example/descendant"), cache=Cache()
            )

    @patch("leaderboards.model_metadata.HfApi")
    @patch("builtins.input", return_value="n")
    def test_missing_base_model_still_prompts(
        self, mock_input: MagicMock, mock_hf_api_class: MagicMock
    ) -> None:
        """Keep prompting when the model card declares no lineage."""
        mock_hf_api_class.return_value.model_info.return_value.card_data.base_model = (
            None
        )
        result = is_trained_from_scratch(
            record=_record(model_name="org/model"),
            trained_from_scratch_patterns=[],
            cache=Cache(),
        )
        assert result is False
        mock_input.assert_called_once()

    def test_missing_parent_does_not_hide_merge_in_another_parent(self) -> None:
        """An unavailable branch does not prevent checking other parents."""
        api = MagicMock()
        api.model_info.side_effect = [
            SimpleNamespace(
                tags=[],
                card_data=SimpleNamespace(
                    base_model=["example/missing", "example/merged"],
                    base_model_relation="fine-tune",
                ),
            ),
            HFValidationError("missing"),
            SimpleNamespace(tags=["mergekit"], card_data=None),
        ]
        with patch("leaderboards.model_metadata.HfApi", return_value=api):
            result = is_merge(record=_record(model_name="example/child"), cache=Cache())
        assert result is True

    @patch("leaderboards.model_metadata.HfApi")
    def test_repairs_boolean_and_string_merge_false_across_suffix_records(
        self, mock_hf_api_class: MagicMock
    ) -> None:
        """Repair serialized false values once for suffixed records."""
        api = mock_hf_api_class.return_value
        api.model_info.return_value.tags = ["merge"]
        cache = Cache(merge={"example/model": False})
        outputs = []
        for merge_value, suffix in [(False, " (val)"), ("false", " (zero-shot)")]:
            record = _record(model_name=f"example/model{suffix}")
            details = record["model_info"]["additional_details"]
            details.update(
                {
                    "merge": merge_value,
                    "generative_type": "base",
                    "commercially_licensed": False,
                    "open": True,
                    "trained_from_scratch": False,
                    "model_url": "https://hf.co/example/model",
                    "release_date": "2025-01-01",
                }
            )
            outputs.append(
                add_missing_entries(
                    record=record, trained_from_scratch_patterns=[], cache=cache
                )["model_info"]["additional_details"]["merge"]
            )
        assert outputs == [True, True]
        api.model_info.assert_called_once_with(repo_id="example/model")

    def test_shared_ancestor_is_queried_once_and_cycles_terminate(self) -> None:
        """Shared graph nodes are fetched once and cyclic lineages terminate."""
        api = MagicMock()
        infos = {
            "example/root": SimpleNamespace(
                tags=[],
                card_data=SimpleNamespace(
                    base_model=["example/left", "example/right"],
                    base_model_relation="fine-tune",
                ),
            ),
            "example/left": SimpleNamespace(
                tags=[],
                card_data=SimpleNamespace(
                    base_model="example/shared", base_model_relation="fine-tune"
                ),
            ),
            "example/right": SimpleNamespace(
                tags=[],
                card_data=SimpleNamespace(
                    base_model="example/shared", base_model_relation="fine-tune"
                ),
            ),
            "example/shared": SimpleNamespace(
                tags=[],
                card_data=SimpleNamespace(
                    base_model="example/root", base_model_relation="fine-tune"
                ),
            ),
        }
        api.model_info.side_effect = lambda repo_id: infos[repo_id]
        cache = Cache()
        with patch("leaderboards.model_metadata.HfApi", return_value=api):
            assert not is_merge(record=_record(model_name="example/root"), cache=cache)
            assert not is_merge(record=_record(model_name="example/left"), cache=cache)
        assert [call.kwargs["repo_id"] for call in api.model_info.call_args_list].count(
            "example/shared"
        ) == 1


@patch("leaderboards.model_metadata.get_model_release_date")
def test_add_missing_entries_caches_missing_release_date(
    mock_release_date: MagicMock,
) -> None:
    """A failed lookup is cached and not repeated for the same model.

    Args:
        mock_release_date:
            Mock release date supplied to the test.
    """
    mock_release_date.return_value = None
    records = [
        {
            "model_info": {
                "name": "org/model",
                "additional_details": {"model_url": "https://hf.co/org/model"},
            }
        }
        for _ in range(2)
    ]
    cache = Cache()

    for record in records:
        _add_missing_entries_with_complete_metadata(record=record, cache=cache)

    mock_release_date.assert_called_once()
    assert "org/model" in cache.release_date
    assert cache.release_date["org/model"] is None


def _add_missing_entries_with_complete_metadata(record: dict, cache: Cache) -> dict:
    """Populate unrelated metadata so release-date tests never prompt.

    Args:
        record:
            Record supplied to the test.
        cache:
            Cache supplied to the test.

    Returns:
        The record after adding any missing metadata.
    """
    additional = record["model_info"]["additional_details"]
    additional.update(
        generative_type="base",
        merge=False,
        commercially_licensed=True,
        open=True,
        trained_from_scratch=False,
    )
    return add_missing_entries(
        record=record,
        trained_from_scratch_patterns=TRAINED_FROM_SCRATCH_PATTERNS,
        cache=cache,
    )


@patch("leaderboards.model_metadata.get_model_release_date")
@patch("leaderboards.model_metadata.get_api_model_release_date")
def test_add_missing_entries_does_not_query_hub_for_api_models(
    mock_api_release_date: MagicMock, mock_hub_release_date: MagicMock
) -> None:
    """API models keep using the API lookup even though they are not Hub repos.

    Args:
        mock_api_release_date:
            Mock api release date supplied to the test.
        mock_hub_release_date:
            Mock hub release date supplied to the test.
    """
    mock_api_release_date.return_value = "2023-06-13"
    record = {
        "model_info": {
            "name": "openai/gpt-4-0613",
            "additional_details": {"model_url": "https://openai.com/gpt-4"},
        }
    }

    _add_missing_entries_with_complete_metadata(record=record, cache=Cache())

    assert mock_api_release_date.call_count == 1
    mock_hub_release_date.assert_not_called()


@patch("leaderboards.model_metadata.ask_user_to_remove_model")
@patch("leaderboards.model_metadata.generate_model_url")
@patch("leaderboards.model_metadata.get_annotated_release_date")
@patch("leaderboards.model_metadata.get_model_release_date")
def test_add_missing_entries_falls_back_to_annotations_for_unreadable_repos(
    mock_release_date: MagicMock,
    mock_annotated: MagicMock,
    mock_generate_url: MagicMock,
    mock_remove: MagicMock,
) -> None:
    """A model whose repository is gone falls back to the manual annotations.

    Renamed and deleted repositories are the one class the Hub history cannot
    answer, and leaving them undated would drop them off a time axis.

    Args:
        mock_release_date:
            Mock release date supplied to the test.
        mock_annotated:
            Mock annotated supplied to the test.
        mock_generate_url:
            Mock generate url supplied to the test.
        mock_remove:
            Mock remove supplied to the test.
    """
    mock_release_date.return_value = None
    mock_generate_url.return_value = None
    mock_remove.return_value = False
    mock_annotated.return_value = "2025-01-30"
    record = {"model_info": {"name": "org/model", "additional_details": {}}}

    _add_missing_entries_with_complete_metadata(record=record, cache=Cache())

    assert record["model_info"]["additional_details"]["release_date"] == "2025-01-30"
    mock_annotated.assert_called_once_with(model_id="org/model")


@patch("leaderboards.model_metadata.ask_user_to_remove_model")
@patch("leaderboards.model_metadata.generate_model_url")
@patch("leaderboards.model_metadata.get_model_release_date")
def test_add_missing_entries_looks_up_hub_history_without_model_url(
    mock_release_date: MagicMock, mock_generate_url: MagicMock, mock_remove: MagicMock
) -> None:
    """A model with no recorded URL is still dated from its Hub history.

    Routing on the stored `model_url` left every model whose URL could not be
    generated without a date, since the API lookup knows nothing about ordinary
    Hub repositories.

    Args:
        mock_release_date:
            Mock release date supplied to the test.
        mock_generate_url:
            Mock generate url supplied to the test.
        mock_remove:
            Mock remove supplied to the test.
    """
    mock_generate_url.return_value = None
    mock_remove.return_value = False
    mock_release_date.return_value = "2024-02-03"
    record = {"model_info": {"name": "org/model", "additional_details": {}}}

    _add_missing_entries_with_complete_metadata(record=record, cache=Cache())

    assert record["model_info"]["additional_details"]["release_date"] == "2024-02-03"
    mock_release_date.assert_called_once()


@patch("leaderboards.model_metadata.get_model_release_date")
def test_add_missing_entries_preserves_existing_release_date(
    mock_release_date: MagicMock,
) -> None:
    """A valid historical release date is never replaced by a lookup.

    Args:
        mock_release_date:
            Mock release date supplied to the test.
    """
    record = {
        "model_info": {
            "name": "org/model",
            "additional_details": {
                "model_url": "https://hf.co/org/model",
                "release_date": "2024-02-03",
            },
        }
    }

    _add_missing_entries_with_complete_metadata(record=record, cache=Cache())

    mock_release_date.assert_not_called()


def test_add_missing_entries_recovers_numeric_metadata(tmp_path: Path) -> None:
    """Enrich sentinel numeric metadata without replacing effective context.

    Args:
        tmp_path:
            Temporary directory for the mocked safe model config.
    """
    record = {
        "model_info": {
            "name": "org/model",
            "additional_details": {
                "num_model_parameters": "-1",
                "max_sequence_length": 1024.0,
                "vocabulary_size": "-1",
                "open": True,
                "model_url": "https://huggingface.co/org/model",
                "generative_type": "base",
                "merge": False,
                "commercially_licensed": False,
                "trained_from_scratch": False,
                "release_date": "2025-01-01",
            },
        },
        "generative": True,
        "eval_library": {
            "additional_details": {"validation_split": False, "few_shot": True}
        },
    }
    cache = Cache()
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps({"vocab_size": 256000, "max_position_embeddings": 8192}),
        encoding="utf-8",
    )
    hub = MagicMock()
    hub.model_info.return_value.safetensors = {"total": 321908998}

    with (
        patch(
            "leaderboards.model_metadata._get_release_date", return_value="2025-01-01"
        ),
        patch("euroeval.numeric_model_metadata.HfApi", return_value=hub),
        patch(
            "euroeval.numeric_model_metadata.hf_hub_download",
            return_value=str(config_path),
        ),
    ):
        enriched = add_missing_entries(
            record=record,
            trained_from_scratch_patterns=TRAINED_FROM_SCRATCH_PATTERNS,
            cache=cache,
        )

    details = enriched["model_info"]["additional_details"]
    assert details["num_model_parameters"] == 321908998
    assert details["vocabulary_size"] == 256000
    assert details["max_sequence_length"] == 1024.0
    assert details["open"] is True
    assert details["model_url"] == "https://huggingface.co/org/model"
    assert details["generative_type"] == "base"
    assert details["merge"] is False
    assert details["commercially_licensed"] is False
    assert details["trained_from_scratch"] is False
    assert details["release_date"] == "2025-01-01"

    extracted = extract_model_metadata(results=[enriched])["org/model"]
    assert extracted["parameters"] == 321908998
    assert extracted["vocabulary_size"] == 256000
    assert extracted["context"] == 1024


@patch("leaderboards.model_metadata.get_model_release_date")
def test_add_missing_entries_repairs_malformed_release_date(
    mock_release_date: MagicMock,
) -> None:
    """Malformed historical dates are replaced with provider metadata.

    Args:
        mock_release_date:
            Mock release date supplied to the test.
    """
    mock_release_date.return_value = "2024-02-03"
    record = {
        "model_info": {
            "name": "org/model",
            "additional_details": {
                "model_url": "https://hf.co/org/model",
                "release_date": "not-a-date",
            },
        }
    }

    _add_missing_entries_with_complete_metadata(record=record, cache=Cache())

    assert record["model_info"]["additional_details"]["release_date"] == "2024-02-03"


def test_add_missing_entries_retries_only_unresolved_numeric_metadata() -> None:
    """Retry one failed field lookup while retaining metadata already recovered."""
    record = {
        "model_info": {
            "name": "org/model",
            "additional_details": {
                "open": True,
                "model_url": "https://huggingface.co/org/model",
                "generative_type": "base",
                "merge": False,
                "commercially_licensed": False,
                "trained_from_scratch": False,
                "release_date": "2025-01-01",
                "max_sequence_length": 10**30,
            },
        },
        "generative": True,
        "eval_library": {
            "additional_details": {"validation_split": False, "few_shot": True}
        },
    }
    cache = Cache()
    with (
        patch(
            "leaderboards.model_metadata._get_release_date", return_value="2025-01-01"
        ),
        patch(
            "leaderboards.model_metadata.recover_numeric_metadata",
            side_effect=[{"vocabulary_size": 32000}, {"num_model_parameters": 12345}],
        ) as recover,
    ):
        add_missing_entries(
            record=record,
            trained_from_scratch_patterns=TRAINED_FROM_SCRATCH_PATTERNS,
            cache=cache,
        )
        add_missing_entries(
            record=record,
            trained_from_scratch_patterns=TRAINED_FROM_SCRATCH_PATTERNS,
            cache=cache,
        )
        add_missing_entries(
            record=record,
            trained_from_scratch_patterns=TRAINED_FROM_SCRATCH_PATTERNS,
            cache=cache,
        )

    details = record["model_info"]["additional_details"]
    assert details["vocabulary_size"] == 32000
    assert details["num_model_parameters"] == 12345
    assert "max_sequence_length" not in details
    recover.assert_called_with(model_id="org/model")
    assert recover.call_count == 2
    assert cache.numeric_metadata_attempts == {"org/model": 2}


@patch("leaderboards.model_metadata.get_api_model_release_date")
def test_add_missing_entries_reuses_api_release_date_for_all_records(
    mock_release_date: MagicMock,
) -> None:
    """Historical API records are enriched without duplicate lookups.

    Args:
        mock_release_date:
            Mock release date supplied to the test.
    """
    mock_release_date.return_value = "2023-06-13"
    records = [
        {
            "model_info": {
                "name": "openai/gpt-4-0613",
                "additional_details": {"model_url": "https://openai.com/gpt-4"},
            }
        }
        for _ in range(2)
    ]

    cache = Cache()
    enriched = [
        _add_missing_entries_with_complete_metadata(record=record, cache=cache)
        for record in records
    ]

    assert all(
        record["model_info"]["additional_details"]["release_date"] == "2023-06-13"
        for record in enriched
    )
    mock_release_date.assert_called_once_with("openai/gpt-4-0613")


@patch("leaderboards.model_metadata.get_model_release_date")
def test_add_missing_entries_uses_first_hf_weights_commit(
    mock_release_date: MagicMock,
) -> None:
    """Historical Hugging Face records use the shared weights-history lookup.

    Args:
        mock_release_date:
            Mock release date supplied to the test.
    """
    mock_release_date.return_value = "2024-02-03"
    record = {
        "model_info": {
            "name": "org/model",
            "additional_details": {"model_url": "https://hf.co/org/model"},
        }
    }

    cache = Cache()
    cache.release_date["org/model"] = "also-not-a-date"

    _add_missing_entries_with_complete_metadata(record=record, cache=cache)

    assert record["model_info"]["additional_details"]["release_date"] == "2024-02-03"
    mock_release_date.assert_called_once()


@patch("leaderboards.model_metadata.get_api_model_release_date")
def test_typesafe_release_date_uses_api_metadata_route(
    mock_release_date: MagicMock,
) -> None:
    """Typesafe hosted model IDs are enriched through API release metadata.

    Args:
        mock_release_date:
            Mock release date supplied to the test.
    """
    mock_release_date.return_value = "2026-09-15"
    record = {
        "model_info": {
            "name": "typesafe/jev-1.13.0",
            "additional_details": {
                "generative": False,
                "generative_type": None,
                "merge": False,
                "commercially_licensed": False,
                "open": False,
                "trained_from_scratch": False,
                "model_url": "https://typesafe.ai",
            },
        },
        "eval_library": {"additional_details": {"few_shot": True}},
    }

    enriched = add_missing_entries(
        record=record, trained_from_scratch_patterns=[], cache=Cache()
    )

    assert enriched["model_info"]["additional_details"]["release_date"] == (
        "2026-09-15"
    )
    mock_release_date.assert_called_once_with("typesafe/jev-1.13.0")
