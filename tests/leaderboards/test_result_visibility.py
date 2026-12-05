"""Exercise result visibility through leaderboard, CLI and core-model interfaces."""

from __future__ import annotations

import csv
import json
from functools import partial
from pathlib import Path

import pytest
from click.testing import CliRunner

from euroeval.canary_evidence import CANARY_PRIVATE_DIR_ENV, CANARY_RESULT_DATASET
from leaderboards import (
    contamination_canary,
    core_models,
    leaderboard_generation,
    leaderboard_visibility,
    result_loading,
    result_processing,
)
from leaderboards.enums import LeaderboardCategory
from leaderboards.leaderboard_generation import PreparedLeaderboardResults
from leaderboards.records import plain_model_id
from leaderboards.result_identity import record_relative_path
from src.scripts import generate_leaderboards
from tests.leaderboards.test_bucket_refresh import FakeBucket, configure

DATASET = "fixture-sentiment"
AUXILIARY = f"{CANARY_RESULT_DATASET}-da"


@pytest.fixture
def bucket(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeBucket:
    """Configure the real bucket sync with an isolated transport adapter.

    Args:
        tmp_path: Temporary directory for the result tree.
        monkeypatch: Fixture for replacing external operations.

    Returns:
        Initially empty fake bucket.
    """
    remote = FakeBucket({})
    configure(monkeypatch=monkeypatch, tmp_path=tmp_path, bucket=remote)
    return remote


@pytest.fixture
def result_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bucket: FakeBucket
) -> Path:
    """Isolate the result tree, staging file and backup effects.

    Args:
        tmp_path: Temporary directory for the result tree.
        monkeypatch: Fixture for replacing external operations.
        bucket: Configured fake transport for bucket discovery.

    Returns:
        Empty result-tree path for the test to populate.
    """
    results = tmp_path / "results"
    monkeypatch.setattr(result_loading, "RESULTS_DIR", results)
    monkeypatch.setattr(result_processing, "RESULTS_DIR", results)
    monkeypatch.setattr(result_loading, "NEW_RESULTS_PATH", tmp_path / "staging.jsonl")
    monkeypatch.setattr(result_loading, "backup_results", lambda *, offsite: None)
    return results


@pytest.mark.parametrize("skip_processing", [False, True])
def test_cli_generates_from_explicit_canary_filtered_records(
    bucket: FakeBucket,
    result_tree: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    skip_processing: bool,
) -> None:
    """Both CLI paths score new evidence and leave raw records visible.

    Args:
        bucket: Fake transport for bucket discovery.
        result_tree: Isolated result tree.
        tmp_path: Temporary directory for files created by the test.
        monkeypatch: Fixture for replacing external operations and private scoring.
        skip_processing: Whether the CLI skips ordinary record processing.
    """
    kept = _record(model_id="org/kept")
    hidden = _record(model_id="org/hidden@old#thinking")
    canary = _record(model_id="org/hidden", dataset=AUXILIARY)
    _store_record(root=result_tree, record=kept)
    _store_record(root=result_tree, record=hidden)
    result_loading.NEW_RESULTS_PATH.write_text(
        json.dumps(canary) + "\n", encoding="utf-8"
    )

    def score(records: list[dict]) -> dict:
        """Simulate a positive private score for the staged canary evidence.

        Args:
            records: Canary records available for private scoring.

        Returns:
            A scoring report for the supplied evidence.
        """
        return {
            "status": "scored" if canary in records else "missing",
            "models": [
                {
                    "model_id": "org/hidden",
                    "contamination_detected": True,
                    "exact_rate_difference": 0.5,
                    "paired_sign_p_value": 0.001,
                }
            ]
            if canary in records
            else [],
        }

    monkeypatch.setattr(contamination_canary, "score_canary_records", score)
    _configure_cli(output=tmp_path, monkeypatch=monkeypatch)

    args = ["--skip-core-models-check", "--no-upload", "--categories", "all_models"]
    if skip_processing:
        args.append("--skip-results-processing")
    outcome = CliRunner().invoke(
        generate_leaderboards.main, args, input="\n", catch_exceptions=False
    )
    assert outcome.exit_code == 0, outcome.output
    assert _csv_models(path=tmp_path / "danish_all_models.csv") == {"org/kept"}
    assert contamination_canary.load_canary_exclusions() == {"org/hidden"}
    assert not result_loading.NEW_RESULTS_PATH.exists()
    raw = result_loading.load_raw_results(backup_offsite=False)
    assert all(record in raw for record in [kept, hidden, canary])
    if skip_processing:
        # Bucket discovery is an external effect; generation and a fresh raw read
        # should both reuse the result of the original discovery.
        assert bucket.list_calls == 1
    else:
        assert len(list(result_tree.glob("*/*.json"))) == 3


def _configure_cli(*, output: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate CLI outputs and use a single language with a fixture task scope.

    Args:
        output: Test leaderboard output directory.
        monkeypatch: Fixture for isolating generation and external effects.
    """
    _configure_generation(output=output, monkeypatch=monkeypatch)
    monkeypatch.setattr(generate_leaderboards, "OUTPUT_DIR", output)
    monkeypatch.setattr(generate_leaderboards, "REPO_ROOT", output)
    monkeypatch.setattr(generate_leaderboards, "MODELS_PY_PATH", output / "models.py")
    monkeypatch.setattr(generate_leaderboards, "LEADERBOARD_CONFIGS_DIR", output)
    monkeypatch.setattr(generate_leaderboards, "MINIMUM_NUMBER_OF_MODEL_RECORDS", 1)
    monkeypatch.setattr(
        generate_leaderboards, "languages_with_official_datasets", lambda: ["danish"]
    )
    monkeypatch.setattr(
        generate_leaderboards, "restore_from_backup_if_missing", lambda: None
    )
    monkeypatch.setattr(
        generate_leaderboards, "backup_results", lambda *, offsite: None
    )


def _configure_generation(*, output: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Render the real leaderboard for a one-dataset fixture scope.

    Args:
        output: Test leaderboard output directory.
        monkeypatch: Fixture for isolating generation paths and dataset configuration.
    """
    monkeypatch.setattr(leaderboard_generation, "OUTPUT_DIR", output)
    monkeypatch.setattr(
        leaderboard_generation,
        "official_datasets_for_language",
        lambda language: {"sentiment-classification": [DATASET]},
    )


def _csv_models(*, path: Path) -> set[str]:
    """Read model IDs from a full leaderboard CSV with its task header.

    Args:
        path: Path to the full leaderboard CSV.

    Returns:
        Model IDs shown in the leaderboard.
    """
    with path.open(newline="", encoding="utf-8") as handle:
        next(handle)  # Task header; the following row names the columns.
        return {plain_model_id(model_id=row["Model"]) for row in csv.DictReader(handle)}


def _record(*, model_id: str, dataset: str = DATASET) -> dict:
    """Construct an EEE record with scores and complete offline metadata.

    Args:
        model_id: Stored model ID.
        dataset: Evaluated dataset.

    Returns:
        The fixture record.
    """
    return {
        "schema_version": "1.0",
        "model_info": {
            "id": model_id,
            "name": model_id,
            "additional_details": {
                "open": True,
                "commercially_licensed": True,
                "trained_from_scratch": False,
                "generative": False,
                "generative_type": None,
                "merge": False,
                "model_url": f"https://example.test/{model_id}",
                "release_date": "2025-01-01",
                "num_model_parameters": 10_000_000,
            },
        },
        "eval_library": {
            "name": "euroeval",
            "version": "19.0.0",
            "additional_details": {
                "dataset": dataset,
                "task": "sentiment-classification",
                "few_shot": True,
                "validation_split": False,
                "raw_results": [
                    {"mcc": 0.6, "macro_f1": 0.7},
                    {"mcc": 0.8, "macro_f1": 0.9},
                ],
            },
        },
        "evaluation_results": [
            {"evaluation_name": "test_mcc", "score_details": {"score": 70}},
            {"evaluation_name": "test_macro_f1", "score_details": {"score": 80}},
        ],
    }


def _store_record(*, root: Path, record: dict) -> None:
    """Write a fixture to its canonical result file.

    Args:
        root: Isolated result tree.
        record: EEE fixture record to persist.
    """
    path = root / record_relative_path(
        model_id=record["model_info"]["id"],
        dataset=record["eval_library"]["additional_details"]["dataset"],
        validation_split=False,
        few_shot=True,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")


def test_cli_replaces_empty_category_and_scope_outputs(
    result_tree: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Removing the last model clears its CSV rows and manifest entries.

    Args:
        result_tree: Isolated result tree.
        tmp_path: Temporary directory for files created by the test.
        monkeypatch: Fixture for isolating external effects and the ranking threshold.
    """
    encoder = _record(model_id="org/encoder")
    decoder = _record(model_id="org/decoder")
    decoder["model_info"]["additional_details"].update(
        generative=True, generative_type="base"
    )
    _store_record(root=result_tree, record=encoder)
    _store_record(root=result_tree, record=decoder)
    exclusions = _exclusion_file(root=tmp_path, monkeypatch=monkeypatch)
    _configure_cli(output=tmp_path, monkeypatch=monkeypatch)
    monkeypatch.setattr(leaderboard_visibility, "MINIMUM_NUMBER_OF_RANKED_ENTRIES", 1)
    args = [
        "--skip-core-models-check",
        "--skip-results-processing",
        "--categories",
        "generative",
        "--categories",
        "all_models",
    ]
    run = partial(
        CliRunner().invoke, generate_leaderboards.main, args, catch_exceptions=False
    )
    manifest = tmp_path / "src/frontend/generated/category-ranked.json"
    generative = tmp_path / "danish_generative.csv"
    all_models = tmp_path / "danish_all_models.csv"
    assert run().exit_code == 0
    assert _csv_models(path=generative) == {"org/decoder"}
    assert _csv_models(path=all_models) == {"org/encoder", "org/decoder"}
    assert json.loads(manifest.read_text())["danish"]["generative"] is True
    assert '"org/decoder"' in (tmp_path / "models.py").read_text()

    _write_exclusions(path=exclusions, models=["org/decoder"])
    assert run().exit_code == 0
    assert _csv_models(path=generative) == set()
    assert _csv_models(path=all_models) == {"org/encoder"}
    assert json.loads(manifest.read_text())["danish"]["generative"] is False
    assert '"org/decoder"' not in (tmp_path / "models.py").read_text()

    _write_exclusions(path=exclusions, models=["org/encoder", "org/decoder"])
    assert run().exit_code == 0
    assert _csv_models(path=all_models) == set()
    assert json.loads(manifest.read_text())["danish"]["all_models"] is False
    for category in ("generative", "all_models"):
        simplified = tmp_path / f"danish_{category}_simplified.csv"
        with simplified.open(newline="", encoding="utf-8") as handle:
            assert list(csv.DictReader(handle)) == []
    assert '"org/encoder"' not in (tmp_path / "models.py").read_text()


def _exclusion_file(*, root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point canary exclusion reads at a temporary private directory.

    Args:
        root: Test directory.
        monkeypatch: Fixture for isolating private state.

    Returns:
        Path to the durable exclusions file.
    """
    directory = root / "private"
    directory.mkdir(mode=0o700)
    monkeypatch.setenv(CANARY_PRIVATE_DIR_ENV, str(directory))
    return directory / "leaderboard-exclusions.json"


def _write_exclusions(*, path: Path, models: list[str]) -> None:
    """Update the on-disk canary exclusions in a test.

    Args:
        path: Private exclusions path.
        models: Excluded base model IDs.
    """
    path.write_text(
        json.dumps(
            {"schema_version": "contamination-canary-exclusions/v1", "models": models}
        ),
        encoding="utf-8",
    )
    path.chmod(0o600)


def test_core_visibility_applies_only_to_result_derived_frontier(
    visibility_records: list[dict],
    result_tree: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hide excluded candidates without banning external core-model sources.

    Args:
        visibility_records: Source records including revisions and variants.
        result_tree: Isolated result tree.
        tmp_path: Temporary directory for files created by the test.
        monkeypatch: Fixture for isolating external sources and task scopes.
    """
    api_id = "openai/gpt-5"
    _store_record(root=result_tree, record=_record(model_id=api_id))
    path = _exclusion_file(root=tmp_path, monkeypatch=monkeypatch)
    _write_exclusions(path=path, models=["org/hidden", api_id, "fresh-electra-small"])
    monkeypatch.setattr(
        core_models, "languages_with_official_datasets", lambda: ["danish"]
    )
    monkeypatch.setattr(
        core_models,
        "official_datasets_for_language",
        lambda language: {"sentiment-classification": [DATASET]},
    )
    monkeypatch.setattr(
        core_models,
        "osai_top_models",
        lambda limit, overrides: [(model, 1) for model in overrides or []],
    )
    monkeypatch.setattr(core_models, "params_from_model_id", lambda model_id: 1.0)
    build = partial(
        core_models.build_core_model_list,
        api_model_ids=[api_id],
        osai_overrides=["org/hidden"],
    )
    before = {model.model_id: model for model in build()}
    assert set(before) == {
        "org/kept",
        "org/bpc",
        "org/hidden",
        api_id,
        "fresh-electra-small",
        "fresh-xlm-roberta-base",
    }
    assert LeaderboardCategory.ALL_MODELS in before["org/kept"].pareto_categories
    assert before["org/hidden"].osai_rank == 1
    assert not before["org/hidden"].pareto_categories
    assert before[api_id].api
    snapshot = leaderboard_generation.prepare_leaderboard_results(
        results=visibility_records, excluded_models={"org/kept"}
    )
    assert "org/kept" not in snapshot.model_results
    assert build() == list(before.values())

    # Even if the scope names a canary dataset, it cannot contribute a frontier.
    monkeypatch.setattr(
        core_models,
        "official_datasets_for_language",
        lambda language: {"sentiment-classification": [AUXILIARY]},
    )
    assert {model.model_id: model for model in build()} == {
        model_id: model
        for model_id, model in before.items()
        if not model.pareto_categories
    }


@pytest.mark.parametrize("entry_point", ["standalone", "core", "cli", "cli-skip"])
def test_corrupt_exclusions_do_not_consume_staging(
    bucket: FakeBucket,
    result_tree: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    entry_point: str,
) -> None:
    """Fail closed without consuming staging or writing public artifacts.

    Args:
        bucket: Fake transport for bucket discovery.
        result_tree: Isolated result tree.
        tmp_path: Temporary directory for files created by the test.
        monkeypatch: Fixture for isolating external effects.
        entry_point: Consumer whose durable exclusion validation is exercised.
    """
    _store_record(root=result_tree, record=_record(model_id="org/canonical"))
    path = _exclusion_file(root=tmp_path, monkeypatch=monkeypatch)
    path.write_text("invalid JSON", encoding="utf-8")
    path.chmod(0o600)
    staging = result_loading.NEW_RESULTS_PATH
    pending = (json.dumps(_record(model_id="org/pending")) + "\n").encode()
    staging.write_bytes(pending)
    report = tmp_path / "report.json"
    monkeypatch.setenv("EUROEVAL_CANARY_REPORT_PATH", str(report))
    _configure_cli(output=tmp_path, monkeypatch=monkeypatch)

    with pytest.raises(RuntimeError, match="private canary exclusions"):
        if entry_point == "standalone":
            _generate_models(output=tmp_path, name="danish")
        elif entry_point == "core":
            core_models.build_core_model_list()
        else:
            args = ["--skip-core-models-check", "--categories", "all_models"]
            if entry_point == "cli-skip":
                args.append("--skip-results-processing")
            CliRunner().invoke(generate_leaderboards.main, args, catch_exceptions=False)

    assert staging.read_bytes() == pending
    assert bucket.list_calls == 0
    assert not list(tmp_path.glob("*.csv"))
    assert not report.exists()
    assert path.read_text(encoding="utf-8") == "invalid JSON"


def _generate_models(
    *, output: Path, name: str, snapshot: PreparedLeaderboardResults | None = None
) -> set[str]:
    """Render a public leaderboard and return its model IDs.

    Args:
        output: Directory holding leaderboard files.
        name: Leaderboard slug.
        snapshot: Explicitly prepared scores, or None for standalone generation.

    Returns:
        Model IDs shown in the full leaderboard.
    """
    leaderboard_generation.generate_leaderboard(
        leaderboard_name=name,
        language_names=["danish"],
        categories=[LeaderboardCategory.ALL_MODELS],
        force=True,
        prepared_results=snapshot,
    )
    return _csv_models(path=output / f"{name}_all_models.csv")


@pytest.mark.parametrize("skip_processing", [False, True])
def test_each_cli_generation_discovers_remote_only_results(
    bucket: FakeBucket,
    result_tree: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    skip_processing: bool,
) -> None:
    """Regeneration sees an added bucket record even with a warm local cache.

    Args:
        bucket: Fake transport for bucket discovery.
        result_tree: Isolated result tree.
        tmp_path: Temporary directory for files created by the test.
        monkeypatch: Fixture for isolating external effects.
        skip_processing: Whether the CLI skips ordinary record processing.
    """
    _store_record(root=result_tree, record=_record(model_id="org/original"))
    _configure_cli(output=tmp_path, monkeypatch=monkeypatch)
    args = ["--skip-core-models-check", "--categories", "all_models"]
    if skip_processing:
        args.append("--skip-results-processing")
    run = partial(
        CliRunner().invoke, generate_leaderboards.main, args, catch_exceptions=False
    )
    output = tmp_path / "danish_all_models.csv"
    assert run().exit_code == 0
    assert _csv_models(path=output) == {"org/original"}
    assert bucket.list_calls == 1

    # Warm the mode used by the next run, including after full processing writes.
    result_loading.load_raw_results(backup_offsite=False, deduplicate=skip_processing)
    discoveries_before = bucket.list_calls
    incoming_path = record_relative_path(
        model_id="org/incoming", dataset=DATASET, validation_split=False, few_shot=True
    )
    bucket.files[str(incoming_path)] = (
        "incoming-hash",
        json.dumps(_record(model_id="org/incoming")).encode(),
    )
    assert not (result_tree / incoming_path).exists()
    assert run().exit_code == 0
    assert _csv_models(path=output) == {"org/original", "org/incoming"}
    assert bucket.list_calls == discoveries_before + 1


def test_snapshots_capture_visibility_without_affecting_raw_results(
    visibility_records: list[dict], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Interleaved snapshots keep their own scores after durable exclusions change.

    Args:
        visibility_records: Source records including auxiliary and BPC records.
        tmp_path: Temporary directory for files created by the test.
        monkeypatch: Fixture for isolating generation and private state.
    """
    exclusions_path = _exclusion_file(root=tmp_path, monkeypatch=monkeypatch)
    _write_exclusions(path=exclusions_path, models=["org/hidden"])
    raw = result_loading.load_raw_results()
    report = tmp_path / "scoring-report.json"
    monkeypatch.setenv("EUROEVAL_CANARY_REPORT_PATH", str(report))
    exclusions = {"org/kept"}
    first = leaderboard_generation.prepare_leaderboard_results(results=raw)
    second = leaderboard_generation.prepare_leaderboard_results(
        results=raw, excluded_models=exclusions
    )
    exclusions.clear()
    _write_exclusions(path=exclusions_path, models=["org/kept", "org/hidden"])
    latest = leaderboard_generation.prepare_leaderboard_results(results=raw)

    assert set(first.metadata) == {"org/kept"}
    assert set(second.metadata) == {
        "org/hidden",
        "org/hidden@old",
        "org/hidden#thinking",
    }
    assert not latest.metadata and not latest.model_results
    assert not report.exists()
    _configure_generation(output=tmp_path, monkeypatch=monkeypatch)
    assert _generate_models(output=tmp_path, name="first", snapshot=first) == {
        "org/kept"
    }
    assert _generate_models(output=tmp_path, name="second", snapshot=second) == set(
        second.metadata
    )
    assert _generate_models(output=tmp_path, name="again", snapshot=first) == {
        "org/kept"
    }
    assert len(raw) == len(visibility_records)
    assert all(record in raw for record in visibility_records)
    assert result_loading.load_raw_results() == raw


def test_standalone_generation_hides_auxiliary_and_durably_excluded_results(
    visibility_records: list[dict], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Standalone generation filters even if a scope includes an auxiliary dataset.

    Args:
        visibility_records: Source records including auxiliary and BPC records.
        tmp_path: Temporary directory for files created by the test.
        monkeypatch: Fixture for isolating generation and private state.
    """
    path = _exclusion_file(root=tmp_path, monkeypatch=monkeypatch)
    _write_exclusions(path=path, models=["org/hidden"])
    raw = result_loading.load_raw_results()
    assert all(record in raw for record in visibility_records)
    _configure_generation(output=tmp_path, monkeypatch=monkeypatch)
    monkeypatch.setattr(
        leaderboard_generation,
        "official_datasets_for_language",
        lambda language: {"sentiment-classification": [DATASET, AUXILIARY]},
    )
    assert _generate_models(output=tmp_path, name="standalone") == {"org/kept"}
    assert result_loading.load_raw_results() == raw

    path.write_text("invalid JSON", encoding="utf-8")
    with pytest.raises(RuntimeError, match="private canary exclusions"):
        _generate_models(output=tmp_path, name="corrupt")
    assert not (tmp_path / "corrupt_all_models.csv").exists()
    assert result_loading.load_raw_results() == raw
    # Explicit snapshots do not depend on the now-invalid durable file.
    explicit = leaderboard_generation.prepare_leaderboard_results(
        results=result_loading.load_raw_results(), excluded_models=()
    )
    assert "org/hidden" in explicit.model_results


@pytest.fixture
def visibility_records(result_tree: Path) -> list[dict]:
    """Store ordinary records, revisions, parameter variants and auxiliary results.

    Args:
        result_tree: Isolated result tree.

    Returns:
        The source result records.
    """
    records = [
        _record(model_id=model_id)
        for model_id in (
            "org/hidden",
            "org/hidden@old",
            "org/hidden#thinking",
            "org/kept",
        )
    ]
    records.append(_record(model_id="org/private", dataset=AUXILIARY))
    records.append({**_record(model_id="org/bpc"), "use_bits_per_character": True})
    for record in records:
        _store_record(root=result_tree, record=record)
    return records
