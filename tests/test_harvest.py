"""Public outcome tests for GitHub result harvesting."""

import json
from pathlib import Path
from types import SimpleNamespace

import harvest
import pytest


def test_preview_and_write_are_idempotent_and_preserve_distinct_identities(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Preview is read-only and writes preserve distinct split/shot identities."""
    monkeypatch.setattr(harvest, "STAGING", tmp_path / "new_results.jsonl")
    monkeypatch.setattr(harvest, "ROOT", tmp_path)
    monkeypatch.setattr(harvest, "RESULTS_DIR", tmp_path / "results")
    records = [
        _record(validation=False, few_shot=False),
        _record(validation=True, few_shot=False),
        _record(validation=False, few_shot=True),
    ]
    body = "\n".join(json.dumps(record) for record in records)

    def gh_api(command: list[str], **_kwargs: object) -> SimpleNamespace:
        endpoint = command[2]
        if endpoint.endswith("issues?state=all&per_page=100"):
            value = [
                {
                    "number": 17,
                    "state": "open",
                    "labels": [{"name": "model evaluation request"}],
                }
            ]
        else:
            value = [{"id": 9, "body": body}]
        return SimpleNamespace(stdout=json.dumps(value), stderr="", returncode=0)

    monkeypatch.setattr(harvest.subprocess, "run", gh_api)
    preview = harvest.collect_results()
    assert preview["ok"] is True
    assert not harvest.STAGING.exists()

    written = harvest.collect_results(write=True)
    assert written["written"] == 3
    assert len(harvest.STAGING.read_text().splitlines()) == 3
    assert harvest.collect_results(write=True)["written"] == 0


def _record(*, validation: bool, few_shot: bool) -> dict[str, object]:
    """Build a minimal public result record.

    Returns:
        Minimal EEE-format record.
    """
    return {
        "model_info": {"id": "org/model@revision"},
        "eval_library": {
            "additional_details": {
                "dataset": "danish-test",
                "validation_split": validation,
                "few_shot": few_shot,
            }
        },
        "results": {"accuracy": 0.8},
    }
