"""Caching of model metadata."""

from __future__ import annotations

import logging
import re
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path

from tqdm.auto import tqdm

from euroeval.string_utils import split_model_id

from .contamination_canary import is_canary_record
from .jsonl_io import load_records_from_result_tree
from .records import plain_model_id

logger = logging.getLogger(__name__)


@dataclass
class Cache:
    """A cache for model metadata.

    Attributes:
        generative_type:
            A mapping from model IDs to their generative type.
        merge:
            A mapping from model IDs to whether they are merges of other models.
        merge_checked:
            Model IDs whose merge status has been resolved during this run.
        merge_parents:
            Model lineage fetched during this run, including unavailable models.
        commercially_licensed:
            A mapping from model IDs to whether they are commercially licensed.
        open:
            A mapping from model IDs to whether they are open (open-weight) or
            closed.
        trained_from_scratch:
            A mapping from model IDs to whether they were trained from scratch.
        model_url:
            A mapping from model IDs to their model URL.
        removed_models:
            Model IDs with an explicit remove decision during this processing run.
        release_date:
            A mapping from model IDs to their ISO-formatted release date.
    """

    generative_type: dict[str, str | None] = field(default_factory=dict)
    merge: dict[str, bool] = field(default_factory=dict)
    merge_checked: set[str] = field(default_factory=set)
    merge_parents: dict[str, list[str]] = field(default_factory=dict)
    commercially_licensed: dict[str, bool] = field(default_factory=dict)
    open: dict[str, bool] = field(default_factory=dict)
    trained_from_scratch: dict[str, bool] = field(default_factory=dict)
    model_url: dict[str, str | None] = field(default_factory=dict)
    removed_models: set[str] = field(default_factory=set)
    release_date: dict[str, str | None] = field(default_factory=dict)
    numeric_metadata: dict[str, dict[str, int]] = field(default_factory=dict)
    numeric_metadata_attempts: dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_results_dir(cls, results_dir: Path) -> "Cache":
        """Create a cache from records in the results directory.

        Walks the JSON tree structure (``results_dir/<model>/*.json``) and
        loads all records. Preserves metadata fields in
        ``model_info.additional_details`` (commercially_licensed, open,
        trained_from_scratch, model_url, etc.).

        Args:
            results_dir:
                The path to the directory containing per-record JSON files
                with metadata.

        Returns:
            A Cache instance populated with model metadata.

        Raises:
            FileNotFoundError:
                If the results directory does not exist.
        """
        if not results_dir.exists():
            raise FileNotFoundError(f"Results directory {results_dir} not found.")

        records = [
            record
            for record in load_records_from_result_tree(results_dir=results_dir)
            if not is_canary_record(record)
        ]

        return cls._from_records(
            records=records, desc="Building caches from results dir"
        )

    @classmethod
    def _from_records(cls, records: list[dict[str, object]], desc: str) -> "Cache":
        """Populate a cache from parsed EEE result records.

        Metadata is read from ``model_info.additional_details``.

        Args:
            records:
                Parsed result records in EEE format.
            desc:
                Progress-bar description.

        Returns:
            A Cache instance populated with model metadata.
        """
        cache = cls()
        for record in tqdm(records, desc=desc):
            model_name = record["model_info"]["name"]

            model_id: str = model_name
            if (match := re.search(r">(.+?)<", model_name)) is not None:
                model_id = match.group(1)
            model_id = _normalise_model_id_for_hf_matching(model_id)

            additional = record["model_info"]["additional_details"]
            if "generative_type" in additional:
                cache.generative_type[model_id] = additional["generative_type"]
            if "merge" in additional:
                merge_value = additional["merge"]
                is_merge = merge_value is True or merge_value == "true"
                cache.merge[model_id] = cache.merge.get(model_id, False) or is_merge
            if "commercially_licensed" in additional:
                cache.commercially_licensed[model_id] = additional[
                    "commercially_licensed"
                ]
            if "open" in additional:
                cache.open[model_id] = additional["open"]
            if "trained_from_scratch" in additional:
                cache.trained_from_scratch[model_id] = additional[
                    "trained_from_scratch"
                ]
            if "model_url" in additional and additional["model_url"] is not None:
                cache.model_url[model_id] = additional["model_url"]
            # Only a resolved date is cached: a stored null means "not known at
            # the time", not "unknowable", so it must not stop a later lookup.
            if additional.get("release_date") is not None:
                cache.release_date[model_id] = additional["release_date"]

        return cache


def _normalise_model_id_for_hf_matching(model_id: str) -> str:
    """Normalise a model ID for Hugging Face URL/repo matching.

    Strips HTML anchor, variant suffixes, AND parameter/revision suffixes.
    This is narrower than :func:`plain_model_id` which preserves #param and
    @revision for meaningful model differentiation.

    Args:
        model_id:
            The model ID to normalise.

    Returns:
        The base repo ID suitable for HF URL comparison (e.g. "org/repo").
    """
    # Strip anchor and variant suffix first
    model_id = plain_model_id(model_id)
    # Then strip #param and @revision for HF repo comparison
    return split_model_id(model_id).model_id


def _is_hf_url_for_model(model_url: str, model_id: str) -> bool:
    """Check if a model URL is a Hugging Face URL for the given model.

    Uses exact repo-path matching to avoid false positives from prefix
    matching (e.g., https://hf.co/org/repo2 should not match org/repo).

    Args:
        model_url:
            The model URL to check.
        model_id:
            The model ID (e.g., ``org/repo``). May contain anchors,
            variant suffixes, or #param/@revision suffixes.

    Returns:
        True if the URL is an HF Hub URL for the model, False otherwise.
    """
    model_id = _normalise_model_id_for_hf_matching(model_id)
    parsed = urllib.parse.urlparse(model_url)
    if parsed.netloc not in (
        "hf.co",
        "huggingface.co",
        "www.hf.co",
        "www.huggingface.co",
    ):
        return False
    # Path should be exactly /{model_id}
    path = parsed.path.rstrip("/")
    return path == f"/{model_id}"
