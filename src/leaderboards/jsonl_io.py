"""JSONL parsing and loading utilities for result records."""

from __future__ import annotations

import json
from pathlib import Path

from tqdm.auto import tqdm

from euroeval.jsonl_io import parse_jsonl_lines

from .eee_validation import has_public_scoring_mode


def load_records_from_jsonl_files(
    paths: list[Path], *, progress_bar: bool = True
) -> list[dict[str, object]]:
    """Load JSONL result records from files.

    Args:
        paths:
            JSONL files to read.
        progress_bar:
            Whether to display loading progress. Defaults to True.

    Returns:
        Parsed records.
    """
    records: list[dict[str, object]] = []
    for path in tqdm(
        paths, desc="Loading result files", unit="file", disable=not progress_bar
    ):
        records.extend(
            parse_jsonl_lines(
                lines=path.read_text(encoding="utf-8").split("\n"), source=str(path)
            )
        )
    return records


def load_records_from_result_tree(results_dir: Path) -> list[dict[str, object]]:
    """Load result records from the JSON tree structure.

    Walks ``results_dir/<model>/<dataset>__<split>__<shot>.json`` files,
    reading each as a single JSON dict. Fails loudly on malformed files.

    Args:
        results_dir:
            The root directory containing model subdirectories with JSON
            result files.

    Returns:
        Parsed records from the tree, excluding ineligible scoring modes.

    Raises:
        json.JSONDecodeError:
            If any JSON file contains malformed JSON.
        ValueError:
            If any JSON file does not contain a dict object.
    """
    records: list[dict[str, object]] = []
    json_files = sorted(results_dir.glob("*/*.json"))

    for path in tqdm(json_files, desc="Loading result files", unit="file"):
        content = path.read_text(encoding="utf-8")
        try:
            record = json.loads(content)
        except json.JSONDecodeError as exc:
            raise json.JSONDecodeError(
                f"Malformed JSON in {path}", exc.doc, exc.pos
            ) from exc

        if not isinstance(record, dict):
            raise ValueError(f"Expected dict in {path}, got {type(record).__name__}")

        if has_public_scoring_mode(record=record):
            records.append(record)

    return records
