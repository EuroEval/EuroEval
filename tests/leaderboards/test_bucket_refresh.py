"""Tests for refreshing canonical result files from the bucket."""

import json
import typing as t
from pathlib import Path

import pytest
from huggingface_hub import BucketFile

from leaderboards import bucket_sync, result_loading
from leaderboards.result_identity import (
    UnresolvedResultConflictError,
    record_relative_path,
)


def test_all_downloads_validate_before_any_file_is_replaced(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A bad later object leaves every installed file and manifest untouched."""
    first_path = "org_model/dataset__test__zeroshot.json"
    second_path = "other_model/dataset__test__zeroshot.json"
    first_data = json.dumps(make_record(score=2)).encode()
    second_record = make_record()
    model_info = t.cast("dict[str, object]", second_record["model_info"])
    model_info["id"] = "wrong/model"
    second_data = json.dumps(second_record).encode()
    bucket = FakeBucket(
        {
            first_path: ("first-new", first_data),
            second_path: ("second-new", second_data),
        }
    )
    configure(monkeypatch, tmp_path, bucket)
    first_destination = tmp_path / "results" / first_path
    second_destination = tmp_path / "results" / second_path
    first_destination.parent.mkdir(parents=True)
    second_destination.parent.mkdir(parents=True)
    first_destination.write_bytes(b"first-old")
    second_destination.write_bytes(b"second-old")
    manifest = tmp_path / ".results-bucket-manifest.json"
    manifest.write_text('{"old": "generation"}', encoding="utf-8")

    with pytest.raises(ValueError, match="identity does not match path"):
        bucket_sync.download_missing_bucket_files()

    assert first_destination.read_bytes() == b"first-old"
    assert second_destination.read_bytes() == b"second-old"
    assert manifest.read_text(encoding="utf-8") == '{"old": "generation"}'


class FakeBucket:
    """In-memory Hugging Face bucket adapter."""

    def __init__(self, files: dict[str, tuple[str, bytes]]) -> None:
        """Initialise the adapter with bucket object contents.

        Args:
            files:
                Bucket paths mapped to fingerprints and bytes.
        """
        self.files = files
        self.download_calls = 0
        self.list_calls = 0
        self.omit_download: set[str] = set()

    def download_bucket_files(self, *, files: list, **kwargs: object) -> None:
        """Write configured downloads to requested temporary destinations."""
        self.download_calls += 1
        for entry, destination in files:
            if entry.path not in self.omit_download:
                Path(destination).write_bytes(self.files[entry.path][1])

    def list_bucket_tree(self, *args: object, **kwargs: object) -> list[BucketFile]:
        """List configured bucket objects.

        Returns:
            The configured bucket entries.
        """
        self.list_calls += 1
        return [
            BucketFile(type="file", path=path, size=len(data), xetHash=fingerprint)
            for path, (fingerprint, data) in self.files.items()
        ]


def configure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, bucket: FakeBucket
) -> None:
    """Configure the refresh function to use a local fake bucket."""
    monkeypatch.setattr(bucket_sync, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(bucket_sync, "HfApi", lambda: bucket)
    monkeypatch.setattr(bucket_sync, "resolve_hf_token", lambda: "token")


def make_record(score: int = 1) -> dict[str, object]:
    """Return a valid EEE result record."""
    return {
        "schema_version": "1.0",
        "model_info": {
            "id": "org/model",
            "additional_details": {
                "commercially_licensed": False,
                "open": True,
                "trained_from_scratch": False,
            },
        },
        "eval_library": {
            "additional_details": {
                "dataset": "dataset",
                "validation_split": False,
                "few_shot": False,
            }
        },
        "evaluation_results": [{"score": score}],
    }


def test_ambiguous_refresh_preserves_files_and_manifest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A same-identity score conflict aborts before refresh mutations."""
    path = "org_model/dataset__test__zeroshot.json"
    local = json.dumps(make_record(score=1)).encode()
    remote = json.dumps(make_record(score=2)).encode()
    bucket = FakeBucket({path: ("remote-generation", remote)})
    configure(monkeypatch, tmp_path, bucket)
    destination = result_path(tmp_path / "results")
    destination.parent.mkdir(parents=True)
    destination.write_bytes(local)
    manifest = tmp_path / ".results-bucket-manifest.json"
    manifest.write_text('{"old": "generation"}', encoding="utf-8")

    with pytest.raises(UnresolvedResultConflictError):
        bucket_sync.download_missing_bucket_files()

    assert destination.read_bytes() == local
    assert manifest.read_text(encoding="utf-8") == '{"old": "generation"}'


def result_path(root: Path) -> Path:
    """Return the canonical result path beneath a result root."""
    return root / "org_model/dataset__test__zeroshot.json"


def test_anchored_record_refreshes_at_canonical_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Anchored display identifiers do not prevent canonical bucket refresh."""
    path = "org_model/dataset__test__zeroshot.json"
    record = make_record()
    model_info = t.cast("dict[str, object]", record["model_info"])
    model_info["id"] = '<a href="https://example.com">org/model</a>'
    data = json.dumps(record).encode()
    bucket = FakeBucket({path: ("hash", data)})
    configure(monkeypatch, tmp_path, bucket)

    assert bucket_sync.download_missing_bucket_files() == 1
    assert result_path(tmp_path / "results").read_bytes() == data


def test_canonical_and_legacy_paths_are_preserved_separately(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Two representations retain their exact bytes and separate destinations."""
    canonical_path = "org_model/dataset__test__zeroshot.json"
    plain_data = json.dumps(make_record()).encode()
    record = make_record()
    anchored = '<a href="https://example.com">org/model</a>'
    t.cast("dict[str, object]", record["model_info"])["id"] = anchored
    anchored_data = json.dumps(record).encode()
    legacy_path = record_relative_path(
        model_id=anchored, dataset="dataset", validation_split=False, few_shot=False
    ).as_posix()
    files = {
        canonical_path: ("plain-hash", plain_data),
        legacy_path: ("legacy-hash", anchored_data),
    }
    configure(monkeypatch, tmp_path, FakeBucket(files))

    assert bucket_sync.download_missing_bucket_files() == 2
    for path, (_, expected) in files.items():
        assert (tmp_path / "results" / path).read_bytes() == expected
    manifest = json.loads((tmp_path / ".results-bucket-manifest.json").read_text())
    assert set(manifest) == set(files)


@pytest.mark.parametrize("changed", [False, True])
@pytest.mark.parametrize("deduplicate", [False, True])
def test_direct_refresh_updates_cached_loader(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, changed: bool, deduplicate: bool
) -> None:
    """Direct refresh invalidates all loader variants only when records change.

    Args:
        monkeypatch: Fixture for local transport and backup adapters.
        tmp_path: Isolated result tree.
        changed: Whether the direct refresh installs new result bytes.
        deduplicate: First loader option variant to populate.
    """
    path = "org_model/dataset__test__zeroshot.json"
    old_record = make_record(score=1)
    old_record["eval_timestamp"] = 100
    new_record = make_record(score=2)
    new_record["eval_timestamp"] = 200
    old = json.dumps(old_record).encode()
    new = json.dumps(new_record).encode()
    assert len(old) == len(new)
    bucket = FakeBucket({path: ("old-hash", old)})
    configure(monkeypatch, tmp_path, bucket)
    monkeypatch.setattr(result_loading, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(result_loading, "NEW_RESULTS_PATH", tmp_path / "new.jsonl")
    backup_modes: list[bool] = []

    def backup(*, offsite: bool = True) -> None:
        """Record the required external backup effect.

        Args:
            offsite: Whether the backup includes offsite archival.
        """
        backup_modes.append(offsite)

    monkeypatch.setattr(result_loading, "backup_results", backup)
    result_loading.reset_leaderboard_result_filter()
    try:
        for mode in [deduplicate, not deduplicate]:
            assert result_loading.load_raw_results(deduplicate=mode) == [old_record]
        assert bucket.list_calls == 2
        assert backup_modes == [True, True]
        # The first refresh must be reflected in the cache's post-load state.
        assert result_loading.load_raw_results(deduplicate=deduplicate) == [old_record]
        assert bucket.list_calls == 2
        assert len(backup_modes) == 2
        if changed:
            bucket.files[path] = ("new-hash", new)
        assert bucket_sync.download_missing_bucket_files() == int(changed)
        expected = new_record if changed else old_record
        for mode in [deduplicate, not deduplicate]:
            assert result_loading.load_raw_results(deduplicate=mode) == [expected]
        assert bucket.list_calls == (5 if changed else 3)
        assert len(backup_modes) == (4 if changed else 2)
    finally:
        result_loading.reset_leaderboard_result_filter()


def test_existing_file_migrates_when_manifest_is_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An existing pre-manifest file is refreshed from bucket state."""
    path = "org_model/dataset__test__zeroshot.json"
    data = json.dumps(make_record()).encode()
    bucket = FakeBucket({path: ("hash", data)})
    configure(monkeypatch, tmp_path, bucket)
    destination = result_path(tmp_path / "results")
    destination.parent.mkdir(parents=True)
    destination.write_text("stale", encoding="utf-8")

    assert bucket_sync.download_missing_bucket_files() == 1
    assert destination.read_bytes() == data


@pytest.mark.parametrize("failure", ["omit", "invalid", "partial"])
def test_failed_download_does_not_replace_file_or_manifest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure: str
) -> None:
    """Incomplete downloads preserve both installed record and generation."""
    path = "org_model/dataset__test__zeroshot.json"
    old = b"previous-good-file"
    data = json.dumps(make_record()).encode()
    if failure == "invalid":
        data = b"not-json"
    elif failure == "partial":
        data = json.dumps({"schema_version": "1"}).encode()
    bucket = FakeBucket({path: ("new-hash", data)})
    if failure == "omit":
        bucket.omit_download.add(path)
    configure(monkeypatch, tmp_path, bucket)
    destination = result_path(tmp_path / "results")
    destination.parent.mkdir(parents=True)
    destination.write_bytes(old)
    manifest = tmp_path / ".results-bucket-manifest.json"
    manifest.write_text('{"old": "generation"}', encoding="utf-8")

    with pytest.raises((ValueError, json.JSONDecodeError)):
        bucket_sync.download_missing_bucket_files()

    assert destination.read_bytes() == old
    assert manifest.read_text(encoding="utf-8") == '{"old": "generation"}'


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model", "other/model"),
        ("dataset", "other-dataset"),
        ("validation_split", True),
        ("few_shot", True),
    ],
)
@pytest.mark.parametrize("legacy_path", [False, True])
def test_identity_mismatch_preserves_file_and_manifest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    field: str,
    value: object,
    legacy_path: bool,
) -> None:
    """A record that disagrees with either storage layout cannot replace state."""
    model_id = (
        '<a href="https://example.com">org/model</a>' if legacy_path else "org/model"
    )
    path = record_relative_path(
        model_id=model_id, dataset="dataset", validation_split=False, few_shot=False
    ).as_posix()
    record = make_record()
    t.cast("dict[str, object]", record["model_info"])["id"] = model_id
    if field == "model":
        model_info = t.cast("dict[str, object]", record["model_info"])
        model_info["id"] = value
    else:
        evaluation = t.cast("dict[str, object]", record["eval_library"])
        additional = t.cast("dict[str, object]", evaluation["additional_details"])
        additional[field] = value
    data = json.dumps(record).encode()
    bucket = FakeBucket({path: ("new-hash", data)})
    configure(monkeypatch, tmp_path, bucket)
    destination = tmp_path / "results" / path
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b"previous-good-file")
    manifest = tmp_path / ".results-bucket-manifest.json"
    manifest.write_text('{"old": "generation"}', encoding="utf-8")

    with pytest.raises(ValueError, match="identity does not match path"):
        bucket_sync.download_missing_bucket_files()

    assert destination.read_bytes() == b"previous-good-file"
    assert manifest.read_text(encoding="utf-8") == '{"old": "generation"}'


@pytest.mark.parametrize("field", ["id", "name"])
@pytest.mark.parametrize("suffix", ["", "@revision#param"])
def test_legacy_anchored_path_is_preserved(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, field: str, suffix: str
) -> None:
    """Exact pre-normalisation anchor paths remain valid storage locations."""
    record = make_record()
    model_info = t.cast("dict[str, object]", record["model_info"])
    anchored = f'<a href="https://example.com">org/model{suffix}</a>'
    if field == "name":
        model_info.pop("id")
        model_info["name"] = anchored
    else:
        model_info["id"] = anchored
    legacy_path = record_relative_path(
        model_id=anchored, dataset="dataset", validation_split=False, few_shot=False
    ).as_posix()
    data = json.dumps(record).encode()
    bucket = FakeBucket({legacy_path: ("legacy-hash", data)})
    configure(monkeypatch, tmp_path, bucket)

    assert bucket_sync.download_missing_bucket_files() == 1
    assert (tmp_path / "results" / legacy_path).read_bytes() == data


@pytest.mark.parametrize(
    "path",
    [
        "_history/object.bin",
        "backups/org_model/dataset__test__zeroshot.json",
        "_history/org_model/dataset__test__zeroshot.json",
    ],
)
def test_non_result_objects_are_ignored(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, path: str
) -> None:
    """History and nested backup objects are not treated as result records."""
    bucket = FakeBucket({path: ("hash", b"history")})
    configure(monkeypatch, tmp_path, bucket)

    assert bucket_sync.download_missing_bucket_files() == 0
    assert bucket.download_calls == 0


def test_preserves_local_only_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Refreshing remote paths does not remove local-only records."""
    path = "org_model/dataset__test__zeroshot.json"
    data = json.dumps(make_record()).encode()
    bucket = FakeBucket({path: ("hash", data)})
    configure(monkeypatch, tmp_path, bucket)
    local_only = tmp_path / "results/local-only.json"
    local_only.parent.mkdir(parents=True)
    local_only.write_text("keep", encoding="utf-8")

    bucket_sync.download_missing_bucket_files()
    assert local_only.read_text(encoding="utf-8") == "keep"


def test_refresh_during_loading_does_not_cache_stale_records(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A refresh after reading cannot pin old records to the new file state.

    Args:
        monkeypatch: Fixture for transport and deterministic refresh timing.
        tmp_path: Isolated result tree.
    """
    path = "org_model/dataset__test__zeroshot.json"
    old_record = make_record(score=1)
    old_record["eval_timestamp"] = 100
    new_record = make_record(score=2)
    new_record["eval_timestamp"] = 200
    bucket = FakeBucket({path: ("old-hash", json.dumps(old_record).encode())})
    configure(monkeypatch, tmp_path, bucket)
    monkeypatch.setattr(result_loading, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(result_loading, "NEW_RESULTS_PATH", tmp_path / "new.jsonl")
    monkeypatch.setattr(result_loading, "backup_results", lambda *, offsite: None)
    read_tree = result_loading.load_records_from_result_tree

    def read_then_refresh(*, results_dir: Path) -> list[dict]:
        """Refresh once after a complete tree read.

        Args:
            results_dir: Result tree to read.

        Returns:
            The records read before the refresh.
        """
        records = read_tree(results_dir=results_dir)
        if bucket.files[path][0] == "old-hash":
            bucket.files[path] = ("new-hash", json.dumps(new_record).encode())
            bucket_sync.download_missing_bucket_files()
        return records

    monkeypatch.setattr(
        result_loading, "load_records_from_result_tree", read_then_refresh
    )
    result_loading.reset_leaderboard_result_filter()
    try:
        assert result_loading.load_raw_results() == [old_record]
        assert result_loading.load_raw_results() == [new_record]
        assert result_loading.load_raw_results() == [new_record]
    finally:
        result_loading.reset_leaderboard_result_filter()


def test_refresh_repairs_invalid_existing_local_record(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A valid remote record replaces malformed local cache bytes."""
    path = "org_model/dataset__test__zeroshot.json"
    data = json.dumps(make_record()).encode()
    configure(monkeypatch, tmp_path, FakeBucket({path: ("remote", data)}))
    destination = result_path(tmp_path / "results")
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b"old!")

    assert bucket_sync.download_missing_bucket_files() == 1
    assert destination.read_bytes() == data


def test_refreshes_same_path_and_size_when_hash_changes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Changed object fingerprints refresh even when byte lengths match."""
    path = "org_model/dataset__test__zeroshot.json"
    old_record = make_record(score=1)
    old_record["eval_timestamp"] = 100
    new_record = make_record(score=2)
    new_record["eval_timestamp"] = 200
    old = json.dumps(old_record).encode()
    new = json.dumps(new_record).encode()
    assert len(old) == len(new)
    bucket = FakeBucket({path: ("new-hash", new)})
    configure(monkeypatch, tmp_path, bucket)
    destination = result_path(tmp_path / "results")
    destination.parent.mkdir(parents=True)
    destination.write_bytes(old)
    (tmp_path / ".results-bucket-manifest.json").write_text(
        json.dumps({path: "old-hash"}), encoding="utf-8"
    )

    assert bucket_sync.download_missing_bucket_files() == 1
    assert destination.read_bytes() == new


def test_unchanged_hash_skips_download(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A matching manifest fingerprint avoids network downloads."""
    path = "org_model/dataset__test__zeroshot.json"
    data = json.dumps(make_record()).encode()
    bucket = FakeBucket({path: ("same-hash", data)})
    configure(monkeypatch, tmp_path, bucket)
    destination = result_path(tmp_path / "results")
    destination.parent.mkdir(parents=True)
    destination.write_bytes(data)
    (tmp_path / ".results-bucket-manifest.json").write_text(
        json.dumps({path: "same-hash"}), encoding="utf-8"
    )

    assert bucket_sync.download_missing_bucket_files() == 0
    assert bucket.download_calls == 0
