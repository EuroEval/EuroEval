"""Tests for trusted manual-result ingestion in the collector CLI."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from click.testing import CliRunner

from euroeval_worker.review import ReviewError
from leaderboards.collection_runtime import CollectionRuntime
from src.scripts import collect_evaluation_results


@pytest.mark.parametrize("scope", ["pending", "rejected", "unconfigured", "obsolete"])
def test_manual_results_do_not_require_volunteer_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scope: str
) -> None:
    """Collect maintainer-provided results independently of volunteer scope."""
    staging = tmp_path / "new_results.jsonl"
    line = json.dumps(
        {
            "model_info": {"id": "org/model@rev"},
            "eval_library": {
                "additional_details": {
                    "dataset": "task",
                    "few_shot": False,
                    "validation_split": False,
                }
            },
        }
    )
    staging.write_text(f"{line}\n")
    original_staging = staging.read_bytes()
    report_path = tmp_path / "report.json"

    runtime = Mock(spec=CollectionRuntime)
    runtime.enter_production.return_value = False
    runtime.update_report.side_effect = lambda *, report: report_path.write_text(
        json.dumps(report)
    )
    monkeypatch.setattr(
        collect_evaluation_results.CollectionRuntime,
        "from_environment",
        Mock(return_value=runtime),
    )
    monkeypatch.setattr(collect_evaluation_results, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(collect_evaluation_results, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(collect_evaluation_results, "NEW_RESULTS_PATH", staging)
    monkeypatch.setattr(
        collect_evaluation_results, "check_required_env_vars", lambda: None
    )
    monkeypatch.setattr(
        collect_evaluation_results, "preflight_volunteer_review", lambda **kwargs: True
    )
    monkeypatch.setattr(collect_evaluation_results, "_fetch_issues", lambda: [])
    monkeypatch.setattr(
        collect_evaluation_results, "_harvest_results", lambda issues: []
    )
    monkeypatch.setattr(
        collect_evaluation_results, "_load_manual_results", lambda: [line]
    )
    monkeypatch.setenv("EUROEVAL_RESULTS_REPORT_PATH", str(report_path))
    if scope == "unconfigured":
        monkeypatch.delenv("HF_STAGING_BUCKET", raising=False)
    else:
        monkeypatch.setenv("HF_STAGING_BUCKET", "private/staging")

    reviewer = Mock()
    reviewer.list_rejected_models.return_value = (
        ["org/model#other"] if scope == "rejected" else []
    )
    reviewer.list_pending_submissions.return_value = (
        [("sid", 1, "contributor", "en")] if scope == "pending" else []
    )
    reviewer.show.return_value = SimpleNamespace(model_id="org/model")
    if scope == "obsolete":
        reviewer.list_rejected_models.side_effect = ReviewError(
            "Manifest scope policy version is not trusted"
        )
    monkeypatch.setattr(
        collect_evaluation_results, "reviewer_from_environment", lambda: reviewer
    )
    upload = Mock(return_value=True)
    monkeypatch.setattr(collect_evaluation_results, "upload_results_to_hf", upload)

    monkeypatch.setattr(
        collect_evaluation_results, "regenerate_leaderboards", lambda **kwargs: True
    )
    monkeypatch.setattr(collect_evaluation_results, "verify_leaderboards", lambda: True)
    monkeypatch.setattr(collect_evaluation_results, "backup_results", lambda: None)

    result = CliRunner().invoke(collect_evaluation_results.main, [])

    assert result.exit_code == 0, (result.output, result.exception)
    assert upload.call_args.kwargs["pending_lines"] == [line]
    assert staging.read_bytes() == original_staging
    assert json.loads(report_path.read_text())["status"] == "completed"
