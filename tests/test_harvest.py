"""Public outcome tests for GitHub result harvesting."""

import io
import json
from http.client import HTTPMessage
from pathlib import Path
from types import SimpleNamespace
from urllib.request import HTTPRedirectHandler, Request

import harvest
import pytest

from leaderboards.eee_validation import validate_eee_record


def test_canonical_duplicates_conflicts_and_canaries_are_not_staged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Deduplicate canonical identities, report payload conflicts, omit canaries."""
    canonical = _record()
    results = tmp_path / "results"
    results.mkdir()
    (results / "canonical.json").write_text(json.dumps(canonical))
    github = GitHub(issue=_issue(), comments=[{"id": 1, "body": json.dumps(canonical)}])
    _configure(monkeypatch, github)
    duplicate = harvest.collect_results(write=True, repo_root=tmp_path)
    assert duplicate["ok"] is True
    assert duplicate["written"] == 0
    assert not (tmp_path / "new_results.jsonl").exists()

    conflict = {
        **canonical,
        "evaluation_results": [{"label": "accuracy", "score": 0.7}],
    }
    other_conflict = {
        **canonical,
        "evaluation_results": [{"label": "accuracy", "score": 0.6}],
    }
    github.comments = [
        {"id": 2, "body": json.dumps(conflict)},
        {"id": 3, "body": json.dumps(other_conflict)},
        {"id": 4, "body": json.dumps(conflict)},
    ]
    report = harvest.collect_results(write=True, repo_root=tmp_path)
    assert report["ok"] is True
    assert report["conflicts"]
    assert report["written"] == 2
    staged = tmp_path / "new_results.jsonl"
    staged_records = [json.loads(line) for line in staged.read_text().splitlines()]
    assert staged_records == [conflict, other_conflict]
    repeated = harvest.collect_results(write=True, repo_root=tmp_path)
    assert repeated["written"] == 0
    assert [json.loads(line) for line in staged.read_text().splitlines()] == (
        staged_records
    )

    canary = _record()
    eval_library = canary["eval_library"]
    assert isinstance(eval_library, dict)
    details = eval_library["additional_details"]
    assert isinstance(details, dict)
    details["dataset"] = "contamination-canary"
    github.comments = [{"id": 2, "body": json.dumps(canary)}]
    omitted = harvest.collect_results(write=True, repo_root=tmp_path)
    assert omitted["records"] == 0
    assert omitted["written"] == 0
    assert json.loads(staged.read_text().splitlines()[0]) == conflict


class GitHub:
    """Faithful gh adapter for GET, rate-limit, pagination, and pipeline checks."""

    def __init__(
        self, *, issue: dict[str, object], comments: list[dict[str, object]]
    ) -> None:
        """Store issue/comment pages for public command behaviour tests."""
        self.issue = issue
        self.comments = comments
        self.calls: list[list[str]] = []

    def run(self, command: list[str], **_kwargs: object) -> SimpleNamespace:
        """Model gh GETs, rate limits, pagination, and empty process checks.

        Returns:
            The simulated subprocess response.

        Raises:
            AssertionError: If an unsupported API command is issued.
        """
        self.calls.append(command)
        if command[0] == "tmux":
            return SimpleNamespace(stdout="", stderr="", returncode=1)
        if command[0] == "pgrep":
            return SimpleNamespace(stdout="", stderr="", returncode=1)
        assert command[:2] == ["gh", "api"]
        assert command[2] == "--method" and command[3] == "GET"
        endpoint = command[4].removeprefix("repos/EuroEval/EuroEval/")
        page = int(
            next(arg.split("=", 1)[1] for arg in command if arg.startswith("page="))
        )
        if endpoint == "rate_limit":
            payload: object = {"resources": {"core": {"remaining": 500}}}
        elif endpoint.startswith("issues?"):
            payload = [self.issue] if page == 1 else []
        elif endpoint.startswith("issues/") and endpoint.endswith(
            "/comments?per_page=100"
        ):
            start = (page - 1) * 100
            payload = self.comments[start : start + 100]
        elif endpoint.startswith("issues/"):
            payload = self.issue
        else:
            raise AssertionError(f"unexpected GitHub endpoint: {endpoint}")
        return SimpleNamespace(stdout=json.dumps(payload), stderr="", returncode=0)


def _configure(monkeypatch: pytest.MonkeyPatch, github: GitHub) -> None:
    monkeypatch.setattr(harvest.subprocess, "run", github.run)


def _issue() -> dict[str, object]:
    return {
        "number": 17,
        "state": "open",
        "body": "",
        "labels": [{"name": harvest.MODEL_REQUEST_LABEL}],
    }


def _record(*, validation: bool = False, few_shot: bool = False) -> dict[str, object]:
    return {
        "schema_version": "1.0",
        "model_info": {"id": "org/model@revision"},
        "eval_library": {
            "additional_details": {
                "dataset": "danish-test",
                "validation_split": validation,
                "few_shot": few_shot,
            },
            "version": "1.0.0",
        },
        "evaluation_results": [{"label": "accuracy", "score": 0.8}],
    }


def test_collects_complete_inline_json_fences_and_jsonl_idempotently(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Accept complete comments in all supported formats and avoid rewrites."""
    records = [
        _record(),
        _record(validation=True),
        _record(few_shot=True),
        _record(validation=True, few_shot=True),
    ]
    comments: list[dict[str, object]] = [
        {"id": 8, "body": "See https://example.com/model-card in this prose."},
        {"id": 9, "body": json.dumps(records[0], indent=2)},
        {"id": 10, "body": f"```json\n{json.dumps(records[1], indent=2)}\n```"},
        {"id": 11, "body": "\n".join(json.dumps(item) for item in records[2:])},
    ]
    github = GitHub(issue=_issue(), comments=comments)
    _configure(monkeypatch, github)

    preview = harvest.collect_results(repo_root=tmp_path)
    assert preview["ok"] is True
    assert preview["records"] == 4
    assert not (tmp_path / "new_results.jsonl").exists()

    written = harvest.collect_results(write=True, repo_root=tmp_path)
    staging = tmp_path / "new_results.jsonl"
    assert written["written"] == 4
    assert len(staging.read_text().splitlines()) == 4
    original = staging.read_bytes()
    repeated = harvest.collect_results(write=True, repo_root=tmp_path)
    assert repeated["written"] == 0
    assert staging.read_bytes() == original
    assert all(
        call[2:4] == ["--method", "GET"] for call in github.calls if call[0] == "gh"
    )


def test_collects_json_attachments_and_ignores_ordinary_links(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Download result attachments while ignoring unrelated links."""
    record = _record()
    body = "See https://example.com/model-card and https://github.com/org/repo/blob/main/result.json"
    github = GitHub(issue=_issue(), comments=[{"id": 3, "body": body}])
    _configure(monkeypatch, github)

    class Opener:
        def open(self, request: object, *, timeout: int) -> io.BytesIO:
            """Return the mocked attachment body for a validated URL."""
            del timeout
            assert (
                "raw.githubusercontent.com/org/repo/main/result.json"
                in request.full_url
            )
            return AttachmentResponse(json.dumps([record]).encode())

    monkeypatch.setattr(
        harvest.urllib.request, "build_opener", lambda *_handlers: Opener()
    )
    report = harvest.collect_results(write=True, repo_root=tmp_path)
    assert report["ok"] is True
    assert report["written"] == 1
    assert report["provenance"][0]["source"].endswith("result.json")
    staged_record = json.loads((tmp_path / "new_results.jsonl").read_text())
    additional = staged_record["model_info"].setdefault("additional_details", {})
    additional.update(
        commercially_licensed=False, open=True, trained_from_scratch=False
    )
    validate_eee_record(record=staged_record)


class AttachmentResponse(io.BytesIO):
    """Small HTTP response adapter for bounded download behaviour."""

    status = 200
    headers: dict[str, str] = {}


def test_collects_serialized_boolean_flags_without_mutating_result_record(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Accept exporter-style boolean strings and preserve the result record."""
    record = _record(validation=True, few_shot=False)
    eval_library = record["eval_library"]
    assert isinstance(eval_library, dict)
    details = eval_library["additional_details"]
    assert isinstance(details, dict)
    details["validation_split"] = "true"
    details["few_shot"] = "false"
    expected = json.dumps(record)
    github = GitHub(issue=_issue(), comments=[{"id": 1, "body": expected}])
    _configure(monkeypatch, github)

    report = harvest.collect_results(write=True, repo_root=tmp_path)

    staging = tmp_path / "new_results.jsonl"
    assert report["ok"] is True
    assert report["staged"] == 1
    assert report["written"] == 1
    assert json.loads(staging.read_text()) == record
    assert details["validation_split"] == "true"
    assert details["few_shot"] == "false"


def test_excluded_comment_models_are_skipped_and_existing_excluded_staging_blocks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Filter comment candidates but preserve unsafe pre-existing manual input."""
    excluded = _record()
    clean = _record()
    clean["model_info"] = {"id": "org/clean@revision"}
    github = GitHub(
        issue=_issue(), comments=[{"id": 1, "body": json.dumps([excluded, clean])}]
    )
    _configure(monkeypatch, github)
    report = harvest.collect_results(
        write=True, repo_root=tmp_path, exclude_models=["org/model#other"]
    )
    staging = tmp_path / "new_results.jsonl"
    assert report["ok"] is True
    assert report["excluded_records"] == 1
    assert report["excluded_models"] == ["org/model"]
    assert report["written"] == 1
    assert json.loads(staging.read_text()) == clean

    staging.write_text(json.dumps(excluded) + "\n")
    original = staging.read_bytes()
    blocked = harvest.collect_results(
        write=True, repo_root=tmp_path, exclude_models=["org/model@revision"]
    )
    assert blocked["ok"] is False
    assert "org/model" in blocked["errors"][0]
    assert staging.read_bytes() == original


def test_final_io_window_preserves_concurrent_append_and_replacement(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Never overwrite edits or a replacement arriving after the append starts."""
    initial = _record()
    staging = tmp_path / "new_results.jsonl"
    staging.write_text(json.dumps(initial))
    candidate = _record(few_shot=True)
    github = GitHub(issue=_issue(), comments=[{"id": 2, "body": json.dumps(candidate)}])
    _configure(monkeypatch, github)
    actual_fsync = harvest.os.fsync
    concurrent = {"mode": "append"}

    def final_io(fd: int) -> None:
        """Inject an uncooperative filesystem change at the durable-write point."""
        actual_fsync(fd)
        if concurrent["mode"] == "append":
            with staging.open("ab") as stream:
                stream.write(
                    (
                        json.dumps(_record(validation=True, few_shot=True)) + "\n"
                    ).encode()
                )
        else:
            replacement = tmp_path / "replacement.jsonl"
            replacement.write_bytes(b"replacement preserved\n")
            replacement.replace(staging)

    monkeypatch.setattr(harvest.os, "fsync", final_io)
    appended = harvest.collect_results(write=True, repo_root=tmp_path)
    assert appended["ok"] is True
    assert json.loads(staging.read_text().splitlines()[-1]) == _record(
        validation=True, few_shot=True
    )

    concurrent["mode"] = "replace"
    github.comments = [{"id": 3, "body": json.dumps(_record(validation=True))}]
    replaced = harvest.collect_results(write=True, repo_root=tmp_path)
    assert replaced["ok"] is False
    assert staging.read_bytes() == b"replacement preserved\n"


def test_invalid_attachment_and_unsafe_result_url_block_all_writes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Reject unsafe result links without creating staging data."""
    github = GitHub(
        issue=_issue(), comments=[{"id": 3, "body": "https://evil.example/result.json"}]
    )
    _configure(monkeypatch, github)
    report = harvest.collect_results(write=True, repo_root=tmp_path)
    assert report["ok"] is False
    assert not (tmp_path / "new_results.jsonl").exists()

    github.comments = [
        {"id": 4, "body": "https://github.com/org/repo/blob/main/result.json"}
    ]

    class InvalidUtf8:
        def open(self, _request: object, *, timeout: int) -> io.BytesIO:
            """Return invalid UTF-8 bytes from a nominally valid attachment."""
            del timeout
            return AttachmentResponse(b"\xff")

    monkeypatch.setattr(
        harvest.urllib.request, "build_opener", lambda *_handlers: InvalidUtf8()
    )
    invalid_utf8 = harvest.collect_results(write=True, repo_root=tmp_path)
    assert invalid_utf8["ok"] is False
    assert not (tmp_path / "new_results.jsonl").exists()

    class RedirectingOpener:
        def __init__(self, handlers: tuple[HTTPRedirectHandler, ...]) -> None:
            """Retain the production redirect policy installed on the opener."""
            self.handler = handlers[0]

        def open(self, request: Request, *, timeout: int) -> io.BytesIO:
            """Model an attachment host redirecting to an untrusted destination.

            Raises:
                AssertionError: If the redirect policy unexpectedly permits the URL.
            """
            del timeout
            self.handler.redirect_request(
                request,
                io.BytesIO(),
                302,
                "Found",
                HTTPMessage(),
                "https://evil.example/redirected.json",
            )
            raise AssertionError("unsafe redirect unexpectedly succeeded")

    monkeypatch.setattr(
        harvest.urllib.request,
        "build_opener",
        lambda *handlers: RedirectingOpener(handlers),
    )
    redirected = harvest.collect_results(write=True, repo_root=tmp_path)
    assert redirected["ok"] is False
    assert not (tmp_path / "new_results.jsonl").exists()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("validation_split", 0),
        ("few_shot", "not-a-boolean"),
        ("validation_split", {}),
        ("few_shot", []),
    ],
)
def test_invalid_identity_flags_do_not_stage_records(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, field: str, value: object
) -> None:
    """Do not interpret arbitrary values as false or unknown identity flags."""
    record = _record()
    eval_library = record["eval_library"]
    assert isinstance(eval_library, dict)
    details = eval_library["additional_details"]
    assert isinstance(details, dict)
    details[field] = value
    github = GitHub(issue=_issue(), comments=[{"id": 1, "body": json.dumps(record)}])
    _configure(monkeypatch, github)

    report = harvest.collect_results(write=True, repo_root=tmp_path)

    assert report["ok"] is False
    assert not (tmp_path / "new_results.jsonl").exists()


def test_invalid_identity_is_blocked_but_null_canary_is_not_staged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Reject absent identity flags while excluding explicit-null canaries."""
    canary = _record()
    eval_library = canary["eval_library"]
    assert isinstance(eval_library, dict)
    details = eval_library["additional_details"]
    assert isinstance(details, dict)
    details["dataset"] = "contamination-canary-export"
    details["validation_split"] = None
    details["few_shot"] = None
    github = GitHub(issue=_issue(), comments=[{"id": 1, "body": json.dumps(canary)}])
    _configure(monkeypatch, github)

    canary_report = harvest.collect_results(repo_root=tmp_path)
    assert canary_report["ok"] is True
    assert canary_report["records"] == 0

    del details["few_shot"]
    github.comments = [{"id": 2, "body": json.dumps(canary)}]
    invalid_report = harvest.collect_results(repo_root=tmp_path)
    assert invalid_report["ok"] is False
    assert not (tmp_path / "new_results.jsonl").exists()


def test_invalid_identity_staging_and_deleted_staging_fail_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Reject malformed identities/staging and never recreate deleted staging."""
    invalid = _record()
    eval_library = invalid["eval_library"]
    assert isinstance(eval_library, dict)
    details = eval_library["additional_details"]
    assert isinstance(details, dict)
    details["validation_split"] = "not-a-boolean"
    github = GitHub(issue=_issue(), comments=[{"id": 1, "body": json.dumps(invalid)}])
    _configure(monkeypatch, github)
    malformed_identity = harvest.collect_results(write=True, repo_root=tmp_path)
    assert malformed_identity["ok"] is False
    assert not (tmp_path / "new_results.jsonl").exists()

    valid = _record()
    github.comments = [{"id": 2, "body": json.dumps(valid)}]
    staging = tmp_path / "new_results.jsonl"
    staging.write_text("invalid staging\n")
    invalid_staging = harvest.collect_results(write=True, repo_root=tmp_path)
    assert invalid_staging["ok"] is False
    assert staging.read_text() == "invalid staging\n"

    staging.write_text(json.dumps(_record()) + "\n")
    different_identity = _record(few_shot=True)
    github.comments = [{"id": 3, "body": json.dumps(different_identity)}]
    original_run = github.run

    def deleting_run(command: list[str], **kwargs: object) -> SimpleNamespace:
        """Delete staging after discovery to exercise the write-time check.

        Returns:
            The GitHub adapter's response for the intercepted command.
        """
        response = original_run(command, **kwargs)
        if command[0] == "gh" and "/comments?" in command[4]:
            staging.unlink()
        return response

    monkeypatch.setattr(harvest.subprocess, "run", deleting_run)
    deleted = harvest.collect_results(write=True, repo_root=tmp_path)
    assert deleted["ok"] is False
    assert not staging.exists()


def test_invalid_selected_issue_and_malformed_candidate_fail_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Reject an explicitly selected unlabelled issue and malformed JSON."""
    github = GitHub(issue={**_issue(), "labels": []}, comments=[])
    _configure(monkeypatch, github)
    report = harvest.collect_results(issue_numbers=[17], repo_root=tmp_path)
    assert report["ok"] is False
    assert "unlabelled" in report["errors"][0]

    github.issue["labels"] = _issue()["labels"]
    github.comments = [{"id": 4, "body": '{"model_info": broken'}]
    malformed = harvest.collect_results(repo_root=tmp_path)
    assert malformed["ok"] is False
    assert not (tmp_path / "new_results.jsonl").exists()


def test_legacy_results_shape_is_not_staged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Reject unsupported legacy records instead of treating them as EEE input."""
    legacy = _record()
    legacy.pop("schema_version")
    legacy.pop("evaluation_results")
    legacy["results"] = {"accuracy": 0.8}
    github = GitHub(issue=_issue(), comments=[{"id": 1, "body": json.dumps(legacy)}])
    _configure(monkeypatch, github)

    report = harvest.collect_results(write=True, repo_root=tmp_path)

    assert report["ok"] is False
    assert not (tmp_path / "new_results.jsonl").exists()


def test_nullable_identity_and_historical_sibling_records_are_skipped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Accept explicit nullable identities and skip enriched canonical records."""
    base = _record()
    eval_library = base["eval_library"]
    assert isinstance(eval_library, dict)
    details = eval_library["additional_details"]
    assert isinstance(details, dict)
    details["validation_split"] = None
    details["few_shot"] = None
    serialized = json.dumps(base)
    results = tmp_path / "results" / "org_model"
    results.mkdir(parents=True)
    stored_base = {
        **base,
        "model_info": {
            "id": "org/model@revision",
            "additional_details": {"open": True},
        },
    }
    (results / "requested.json").write_text(json.dumps(stored_base))
    sibling = _record()
    sibling["model_info"] = {"id": "org/sibling@revision"}
    stored_sibling = {
        **sibling,
        "model_info": {
            "id": "org/sibling@revision",
            "additional_details": {"open": True},
        },
    }
    (results / "sibling.json").write_text(json.dumps(stored_sibling))
    github = GitHub(
        issue={**_issue(), "body": "### Model ID\n\norg/model"},
        comments=[
            {"id": 1, "body": serialized},
            {"id": 2, "body": json.dumps(sibling)},
        ],
    )
    _configure(monkeypatch, github)

    report = harvest.collect_results(write=True, repo_root=tmp_path)

    assert report["ok"] is True
    assert report["staged"] == 0
    assert report["duplicates"] == 2
    assert not (tmp_path / "new_results.jsonl").exists()

    changed_sibling = {
        **sibling,
        "evaluation_results": [{"label": "accuracy", "score": 0.9}],
    }
    new_sibling = _record(few_shot=True)
    new_sibling["model_info"] = {"id": "org/sibling@revision"}
    for incoming in (changed_sibling, new_sibling):
        github.comments = [{"id": 3, "body": json.dumps(incoming)}]
        changed_report = harvest.collect_results(repo_root=tmp_path)
        assert changed_report["ok"] is False
        assert "does not match issue model" in str(changed_report["errors"])

    contradictory = {
        **base,
        "model_info": {
            "id": "org/model@revision",
            "additional_details": {"open": False},
        },
    }
    github.comments = [{"id": 4, "body": json.dumps(contradictory)}]
    conflict_report = harvest.collect_results(repo_root=tmp_path)
    assert conflict_report["ok"] is True
    assert conflict_report["staged"] == 1
    assert conflict_report["conflicts"] == [
        ["org/model@revision", "danish-test", None, None]
    ]
    assert json.loads((results / "requested.json").read_text()) == stored_base


@pytest.mark.parametrize(
    ("validation", "few_shot"), [(None, True), (True, None), (None, None)]
)
def test_nullable_result_identity_is_staged_without_coercion(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    validation: bool | None,
    few_shot: bool | None,
) -> None:
    """Preserve explicit unknown/not-applicable flags in novel EEE records."""
    record = _record()
    eval_library = record["eval_library"]
    assert isinstance(eval_library, dict)
    details = eval_library["additional_details"]
    assert isinstance(details, dict)
    details.update(validation_split=validation, few_shot=few_shot)
    github = GitHub(issue=_issue(), comments=[{"id": 1, "body": json.dumps(record)}])
    _configure(monkeypatch, github)

    report = harvest.collect_results(write=True, repo_root=tmp_path)

    assert report["ok"] is True
    assert report["written"] == 1
    assert json.loads((tmp_path / "new_results.jsonl").read_text()) == record


def test_paginated_comments_are_harvested_and_invalid_metadata_blocks_writes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Read comments beyond page one and reject malformed supplied enrichment."""
    comments: list[dict[str, object]] = [
        {"id": index, "body": "Ordinary prose."} for index in range(100)
    ]
    comments.append({"id": 101, "body": json.dumps(_record())})
    github = GitHub(issue=_issue(), comments=comments)
    _configure(monkeypatch, github)
    report = harvest.collect_results(repo_root=tmp_path)
    assert report["ok"] is True
    assert report["records"] == 1
    assert any("page=2" in " ".join(call) for call in github.calls)

    invalid = _record()
    invalid["open"] = "yes"
    github.comments = [{"id": 102, "body": json.dumps(invalid)}]
    blocked = harvest.collect_results(write=True, repo_root=tmp_path)
    assert blocked["ok"] is False
    assert not (tmp_path / "new_results.jsonl").exists()


def test_pipeline_and_staging_changes_during_collection_block_write(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Avoid replacing concurrent staging and block active writers."""
    record = _record()
    github = GitHub(issue=_issue(), comments=[{"id": 1, "body": json.dumps(record)}])
    _configure(monkeypatch, github)
    staging = tmp_path / "new_results.jsonl"
    original_run = github.run

    def concurrent_run(command: list[str], **kwargs: object) -> SimpleNamespace:
        response = original_run(command, **kwargs)
        if command[0] == "gh" and "/comments?" in command[4]:
            staging.write_text("concurrent writer\n")
        return response

    monkeypatch.setattr(harvest.subprocess, "run", concurrent_run)
    report = harvest.collect_results(write=True, repo_root=tmp_path)
    assert report["ok"] is False
    assert staging.read_text() == "concurrent writer\n"

    def active_run(command: list[str], **kwargs: object) -> SimpleNamespace:
        if command[0] == "pgrep":
            return SimpleNamespace(
                stdout="42 make leaderboards\n", stderr="", returncode=0
            )
        return original_run(command, **kwargs)

    monkeypatch.setattr(harvest.subprocess, "run", active_run)
    staging.unlink()
    blocked = harvest.collect_results(write=True, repo_root=tmp_path)
    assert blocked["ok"] is False
    assert not staging.exists()
