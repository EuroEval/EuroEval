"""Tests for backup validation of raw vs processed results."""

from __future__ import annotations

import json
import logging
import tarfile
import typing as t
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from leaderboards.backup import (
    _archive_offsite,
    _content_hash,
    _extract_backup,
    _remove_archived_local,
    _validate_results,
    _write_snapshot,
    archive_results_snapshot,
    backup_results,
    restore_from_backup_if_missing,
)
from leaderboards.eee_validation import validate_eee_record


class TestArchiveOffsite:
    """Tests for archiving snapshots into the Jottacloud Archive namespace."""

    def test_connected_jottad_archive_failure_does_not_start_the_app(
        self, tmp_path: Path
    ) -> None:
        """A permission error after connecting must not launch the app.

        Args:
            tmp_path:
                Temporary directory for files created by the test.
        """
        snapshot = tmp_path / "results.tar.gz"
        snapshot.write_bytes(b"x")
        app = tmp_path / "Jottacloud.app"
        app.mkdir()
        failure = MagicMock(
            returncode=1, stdout="", stderr="connected to jottad; permission denied"
        )
        with (
            patch(
                "leaderboards.backup._jotta_cli",
                return_value=Path("/usr/bin/jotta-cli"),
            ),
            patch("leaderboards.backup.JOTTACLOUD_APP_PATH", app),
            patch(
                "leaderboards.backup.subprocess.run", return_value=failure
            ) as mock_run,
        ):
            assert not _archive_offsite(snapshot)

        assert mock_run.call_count == 1

    def test_connection_failure_starts_app_and_retries(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A missing daemon is recovered by starting Jottacloud and retrying.

        Args:
            tmp_path:
                Temporary directory for files created by the test.
            caplog:
                Fixture for capturing log records during the test.
        """
        snapshot = tmp_path / "results.tar.gz"
        snapshot.write_bytes(b"x")
        app = tmp_path / "Jottacloud.app"
        app.mkdir()
        failure = MagicMock(
            returncode=1, stdout="", stderr="Could not connect to jottad"
        )
        launch = MagicMock(returncode=0, stdout="", stderr="")
        success = MagicMock(returncode=0, stdout="", stderr="")
        with (
            patch(
                "leaderboards.backup._jotta_cli",
                return_value=Path("/usr/bin/jotta-cli"),
            ),
            patch("leaderboards.backup.JOTTACLOUD_APP_PATH", app),
            patch(
                "leaderboards.backup.subprocess.run",
                side_effect=[failure, launch, success],
            ) as mock_run,
            patch("leaderboards.backup.time.sleep") as mock_sleep,
            patch("leaderboards.backup._is_archived", return_value=True),
            caplog.at_level(logging.INFO),
        ):
            assert _archive_offsite(snapshot)

        assert mock_run.call_args_list[1].args[0] == ["open", "-a", str(app)]
        assert mock_run.call_args_list[2].args[0][1] == "archive"
        mock_sleep.assert_called_once()
        assert any("retrying archive upload" in r.message for r in caplog.records)

    def test_failed_upload_warns_without_failing_the_run(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """An unusable client, e.g. one with no device configured, only warns.

        Args:
            tmp_path:
                Temporary directory for files created by the test.
            caplog:
                Fixture for capturing log records during the test.
        """
        snapshot = tmp_path / "results.tar.gz"
        snapshot.write_bytes(b"x")
        failure = MagicMock(returncode=1, stdout="", stderr="device name not set")
        with (
            patch(
                "leaderboards.backup._jotta_cli",
                return_value=Path("/usr/bin/jotta-cli"),
            ),
            patch("leaderboards.backup.subprocess.run", return_value=failure),
            caplog.at_level(logging.WARNING),
        ):
            _archive_offsite(snapshot)

        assert any("Jottacloud" in record.message for record in caplog.records)

    def test_missing_app_keeps_connection_failure_best_effort(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A missing app does not add a launch attempt to the existing warning.

        Args:
            tmp_path:
                Temporary directory for files created by the test.
            caplog:
                Fixture for capturing log records during the test.
        """
        snapshot = tmp_path / "results.tar.gz"
        snapshot.write_bytes(b"x")
        failure = MagicMock(
            returncode=1, stdout="", stderr="Could not connect to jottad"
        )
        with (
            patch(
                "leaderboards.backup._jotta_cli",
                return_value=Path("/usr/bin/jotta-cli"),
            ),
            patch("leaderboards.backup.JOTTACLOUD_APP_PATH", tmp_path / "missing.app"),
            patch(
                "leaderboards.backup.subprocess.run", return_value=failure
            ) as mock_run,
            caplog.at_level(logging.WARNING),
        ):
            assert not _archive_offsite(snapshot)

        assert mock_run.call_count == 1
        assert any("Could not archive" in record.message for record in caplog.records)

    def test_missing_client_warns_without_failing_the_run(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Without the Jottacloud tool the local snapshot still counts.

        The snapshot is already on disk, so a missing off-site copy is worth a
        warning, not a failed leaderboard run.

        Args:
            tmp_path:
                Temporary directory for files created by the test.
            caplog:
                Fixture for capturing log records during the test.
        """
        snapshot = tmp_path / "results.tar.gz"
        snapshot.write_bytes(b"x")
        with (
            patch("leaderboards.backup._jotta_cli", return_value=None),
            caplog.at_level(logging.WARNING),
        ):
            _archive_offsite(snapshot)

        assert any("Jottacloud" in record.message for record in caplog.records)

    def test_reachable_jottad_does_not_start_the_app(self, tmp_path: Path) -> None:
        """A successful first upload must not launch the desktop app.

        Args:
            tmp_path:
                Temporary directory for files created by the test.
        """
        snapshot = tmp_path / "results.tar.gz"
        snapshot.write_bytes(b"x")
        success = MagicMock(returncode=0, stdout="", stderr="")
        app = tmp_path / "Jottacloud.app"
        app.mkdir()
        with (
            patch(
                "leaderboards.backup._jotta_cli",
                return_value=Path("/usr/bin/jotta-cli"),
            ),
            patch("leaderboards.backup.JOTTACLOUD_APP_PATH", app),
            patch(
                "leaderboards.backup.subprocess.run", return_value=success
            ) as mock_run,
            patch("leaderboards.backup._is_archived", return_value=True),
        ):
            assert _archive_offsite(snapshot)

        assert mock_run.call_count == 1
        assert mock_run.call_args.args[0][1] == "archive"

    def test_unlisted_upload_keeps_the_local_copy(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A zero exit code without a stored file must not free the local copy.

        Args:
            tmp_path:
                Temporary directory for files created by the test.
            caplog:
                Fixture for capturing log records during the test.
        """
        snapshot = tmp_path / "results_20260901_120000_deadbeef.tar.gz"
        snapshot.write_bytes(b"x")
        success = MagicMock(returncode=0, stdout="", stderr="")
        with (
            patch(
                "leaderboards.backup._jotta_cli",
                return_value=Path("/usr/bin/jotta-cli"),
            ),
            patch("leaderboards.backup.subprocess.run", return_value=success),
            patch("leaderboards.backup._archived_backups", return_value=[]),
            caplog.at_level(logging.WARNING),
        ):
            archived = _archive_offsite(snapshot)

        assert not archived
        assert snapshot.exists()
        assert any("keeping the local copy" in r.message for r in caplog.records)

    def test_unrelated_archive_failure_does_not_start_the_app(
        self, tmp_path: Path
    ) -> None:
        """An archive error unrelated to jottad must not open the app.

        Args:
            tmp_path:
                Temporary directory for files created by the test.
        """
        snapshot = tmp_path / "results.tar.gz"
        snapshot.write_bytes(b"x")
        app = tmp_path / "Jottacloud.app"
        app.mkdir()
        failure = MagicMock(returncode=1, stdout="", stderr="permission denied")
        with (
            patch(
                "leaderboards.backup._jotta_cli",
                return_value=Path("/usr/bin/jotta-cli"),
            ),
            patch("leaderboards.backup.JOTTACLOUD_APP_PATH", app),
            patch(
                "leaderboards.backup.subprocess.run", return_value=failure
            ) as mock_run,
        ):
            assert not _archive_offsite(snapshot)

        assert mock_run.call_count == 1

    def test_uploads_to_the_archive_backups_directory(self, tmp_path: Path) -> None:
        """Snapshots go to Archive/backups, keeping their timestamped name.

        The remote path must end in the filename: `--remote=backups` on its own
        stores the snapshot as a *file* called "backups" rather than a folder.

        Args:
            tmp_path:
                Temporary directory for files created by the test.
        """
        snapshot = tmp_path / "results_20260901_120000_deadbeef.tar.gz"
        snapshot.write_bytes(b"x")
        with (
            patch(
                "leaderboards.backup._jotta_cli",
                return_value=Path("/usr/bin/jotta-cli"),
            ),
            patch("leaderboards.backup.subprocess.run") as mock_run,
            patch(
                "leaderboards.backup._archived_backups",
                return_value=[
                    {"name": snapshot.name, "size": 1, "modified": 1_700_000_000_000}
                ],
            ),
        ):
            mock_run.return_value = MagicMock(returncode=0, stdout="", stderr="")
            archived = _archive_offsite(snapshot)

        assert archived
        command = mock_run.call_args.args[0]
        assert command[:3] == ["/usr/bin/jotta-cli", "archive", str(snapshot)]
        assert command[3] == f"--remote=backups/{snapshot.name}"
        assert "--nogui" in command, "the client needs no terminal when unattended"


class TestBackupResultsIntegration:
    """Integration tests for backup_results with tree structure results."""

    def test_already_archived_snapshot_is_not_uploaded_again(
        self, tmp_path: Path
    ) -> None:
        """An unchanged snapshot already in the Archive needs no re-upload."""
        results = tmp_path / "results"
        model_dir = results / "model"
        model_dir.mkdir(parents=True)
        (model_dir / "record.json").write_text(
            json.dumps(_create_eee_record()), encoding="utf-8"
        )
        backups = tmp_path / "backups"
        with (
            patch("leaderboards.backup.RESULTS_DIR", results),
            patch("leaderboards.backup.BACKUPS_DIR", backups),
            patch("leaderboards.backup.BACKUPS_MAX_BYTES", 10**9),
        ):
            snapshot = backup_results(source=results, offsite=False)
            assert snapshot is not None
            listing = json.dumps(
                {
                    "Files": [
                        {
                            "Name": snapshot.name,
                            "Size": snapshot.stat().st_size,
                            "Modified": 1,
                        }
                    ]
                }
            )
            with (
                patch("leaderboards.backup.shutil.which", return_value="jotta-cli"),
                patch(
                    "leaderboards.backup.subprocess.run",
                    return_value=MagicMock(returncode=0, stdout=listing, stderr=""),
                ) as run,
            ):
                assert backup_results(source=results, offsite=True) is None

        assert all(command.args[0][1] == "ls" for command in run.call_args_list)
        assert snapshot.is_file()

    def test_archive_snapshot_rejects_missing_local_copy(self, tmp_path: Path) -> None:
        """The offsite interface cannot claim success without a local archive."""
        with pytest.raises(FileNotFoundError):
            archive_results_snapshot(backup_path=tmp_path / "missing.tar.gz")

    def test_backup_results_with_raw_results_no_precious_metadata(
        self, temp_results_dir: Path, tmp_path: Path
    ) -> None:
        """backup_results should succeed with raw results missing precious metadata.

        Args:
            temp_results_dir:
                Temp results dir supplied to the test.
            tmp_path:
                Temporary directory for files created by the test.
        """
        # Create tree structure with result file without precious metadata
        record = _create_eee_record(include_precious_metadata=False)
        model_dir = temp_results_dir / "test_model"
        model_dir.mkdir()
        json_file = model_dir / "dataset__test__zero.json"
        json_file.write_text(json.dumps(record), encoding="utf-8")

        # Create temp backup directory
        backup_dir = tmp_path / "backups"
        backup_dir.mkdir()

        with (
            patch("leaderboards.backup.RESULTS_DIR", temp_results_dir),
            patch("leaderboards.backup.BACKUPS_DIR", backup_dir),
            patch("leaderboards.backup.BACKUPS_MAX_BYTES", 1024 * 1024 * 10),
            patch("leaderboards.backup._archive_offsite", return_value=True),
            patch("leaderboards.backup._archived_backups", return_value=[]),
        ):
            # Should not raise - raw results are allowed to miss precious metadata
            backup_path = backup_results(source=temp_results_dir)
            assert backup_path is not None
            assert backup_path.exists()

    def test_offsite_false_keeps_local_snapshot_without_upload(
        self, tmp_path: Path
    ) -> None:
        """Local recovery remains available when offsite upload is disabled."""
        results = tmp_path / "results"
        model_dir = results / "model"
        model_dir.mkdir(parents=True)
        (model_dir / "record.json").write_text(
            json.dumps(_create_eee_record()), encoding="utf-8"
        )
        backups = tmp_path / "backups"
        with (
            patch("leaderboards.backup.RESULTS_DIR", results),
            patch("leaderboards.backup.BACKUPS_DIR", backups),
            patch("leaderboards.backup.BACKUPS_MAX_BYTES", 10**9),
        ):
            snapshot = backup_results(source=results, offsite=False)

        assert snapshot is not None
        assert snapshot.is_file()

    def test_recovery_snapshot_is_archived_on_final_run_without_recompression(
        self, tmp_path: Path
    ) -> None:
        """An unchanged recovery snapshot can be uploaded on the final run."""
        results = tmp_path / "results"
        model_dir = results / "model"
        model_dir.mkdir(parents=True)
        (model_dir / "record.json").write_text(
            json.dumps(_create_eee_record()), encoding="utf-8"
        )
        backups = tmp_path / "backups"
        with (
            patch("leaderboards.backup.RESULTS_DIR", results),
            patch("leaderboards.backup.BACKUPS_DIR", backups),
            patch("leaderboards.backup.BACKUPS_MAX_BYTES", 10**9),
            patch(
                "leaderboards.backup.archive_results_snapshot", return_value=True
            ) as archive,
            patch(
                "leaderboards.backup.subprocess.run",
                return_value=MagicMock(returncode=0, stdout='{"Files": []}', stderr=""),
            ),
        ):
            recovery_snapshot = backup_results(source=results, offsite=False)
            assert recovery_snapshot is not None
            final_snapshot = backup_results(source=results, offsite=True)

        assert final_snapshot is None
        assert list(backups.glob("results_*.tar.gz")) == [recovery_snapshot]
        archive.assert_called_once_with(backup_path=recovery_snapshot)

    def test_unchanged_snapshot_retries_failed_offsite_archive(
        self, tmp_path: Path
    ) -> None:
        """A failed upload is retried when unchanged results are backed up."""
        results = tmp_path / "results"
        model_dir = results / "model"
        model_dir.mkdir(parents=True)
        (model_dir / "record.json").write_text(
            json.dumps(_create_eee_record()), encoding="utf-8"
        )
        backups = tmp_path / "backups"
        with (
            patch("leaderboards.backup.RESULTS_DIR", results),
            patch("leaderboards.backup.BACKUPS_DIR", backups),
            patch("leaderboards.backup.BACKUPS_MAX_BYTES", 10**9),
            patch(
                "leaderboards.backup.archive_results_snapshot",
                side_effect=[False, True],
            ) as archive,
            patch(
                "leaderboards.backup.subprocess.run",
                return_value=MagicMock(returncode=0, stdout='{"Files": []}', stderr=""),
            ),
        ):
            snapshot = backup_results(source=results, offsite=True)
            retry_result = backup_results(source=results, offsite=True)

        assert snapshot is not None
        assert retry_result is None
        assert archive.call_count == 2
        assert snapshot.is_file()


def _create_eee_record(
    model_name: str = "test/model", include_precious_metadata: bool = False
) -> dict[str, t.Any]:
    """Create a minimal EEE-format record.

    Args:
        model_name (optional):
            Model name for the record. Defaults to "test/model".
        include_precious_metadata (optional):
            Whether to include precious metadata fields. Defaults to False.

    Returns:
        A minimal EEE-format record dictionary.
    """
    record: dict[str, t.Any] = {
        "schema_version": "1.0",
        "model_info": {"name": model_name, "additional_details": {}},
        "eval_library": {"name": "euroeval", "additional_details": {}},
        "evaluation_results": [],
    }
    if include_precious_metadata:
        record["model_info"]["additional_details"].update(
            {"commercially_licensed": False, "open": True, "trained_from_scratch": True}
        )
    return record


class TestRemoveArchivedLocal:
    """Tests for releasing local disk once snapshots are stored off-machine."""

    def test_only_confirmed_and_superseded_snapshots_are_removed(
        self, tmp_path: Path
    ) -> None:
        """The newest snapshot stays, as do any we could not archive.

        Args:
            tmp_path:
                Temporary directory for files created by the test.
        """
        archived = tmp_path / "results_20260901_120000_deadbeef.tar.gz"
        unarchived = tmp_path / "results_20260901_130000_cafebabe.tar.gz"
        keep = tmp_path / "results_20260902_120000_ed2bfa5a6734.tar.gz"
        for backup in (archived, unarchived, keep):
            backup.write_bytes(b"x")
        listing = [{"name": archived.name, "size": 1, "modified": 1_700_000_000_000}]

        with (
            patch("leaderboards.backup.BACKUPS_DIR", tmp_path),
            patch("leaderboards.backup._archived_backups", return_value=listing),
        ):
            removed = _remove_archived_local(keep=keep)

        assert removed == 1
        assert not archived.exists()
        assert unarchived.exists(), (
            "no off-machine copy existed, so this was the only one"
        )
        assert keep.exists(), "the newest snapshot is the local restore copy"

    def test_successful_run_stops_local_snapshots_accumulating(
        self, temp_results_dir: Path, tmp_path: Path
    ) -> None:
        """An archived run leaves one snapshot behind, not one per run.

        Args:
            temp_results_dir:
                Temp results dir supplied to the test.
            tmp_path:
                Temporary directory for files created by the test.
        """
        record = _create_eee_record(include_precious_metadata=False)
        model_dir = temp_results_dir / "test_model"
        model_dir.mkdir()
        (model_dir / "dataset__test__zero.json").write_text(
            json.dumps(record), encoding="utf-8"
        )

        backup_dir = tmp_path / "backups"
        backup_dir.mkdir()
        previous = backup_dir / "results_20260101_120000_aaaaaaaaaaaa.tar.gz"
        previous.write_bytes(b"x")

        with (
            patch("leaderboards.backup.RESULTS_DIR", temp_results_dir),
            patch("leaderboards.backup.BACKUPS_DIR", backup_dir),
            patch("leaderboards.backup._archive_offsite", return_value=True),
            patch(
                "leaderboards.backup._archived_backups",
                return_value=[
                    {"name": previous.name, "size": 1, "modified": 1_700_000_000_000}
                ],
            ),
        ):
            backup_path = backup_results(source=temp_results_dir)

        assert backup_path is not None
        assert backup_path.exists()
        assert not previous.exists()


class TestTreeStructureBackup:
    """Tests for backup/restore with the new tree layout."""

    def test_content_hash_uses_tree_paths(self, tmp_path: Path) -> None:
        """_content_hash should use relative paths in tree for stable ordering.

        Args:
            tmp_path:
                Temporary directory for files created by the test.
        """
        model_dir = tmp_path / "model_A"
        model_dir.mkdir()

        file1 = model_dir / "dataset1__test__zero.json"
        file2 = model_dir / "dataset2__val__few.json"
        file1.write_text("content1", encoding="utf-8")
        file2.write_text("content2", encoding="utf-8")

        # Hash should be stable with different orderings
        hash1 = _content_hash(paths=[file1, file2])
        hash2 = _content_hash(paths=[file2, file1])
        assert hash1 == hash2, "Hash should be order-independent"

    def test_extract_backup_preserves_tree_structure(self, tmp_path: Path) -> None:
        """_extract_backup should preserve the tree structure on extraction.

        Args:
            tmp_path:
                Temporary directory for files created by the test.
        """
        # Create a backup with tree structure
        backup_dir = tmp_path / "backup"
        backup_dir.mkdir()

        # Create source tree
        source = tmp_path / "source"
        model_dir = source / "test_model"
        model_dir.mkdir(parents=True)
        record = _create_eee_record(model_name="test_model")
        json_file = model_dir / "dataset__test__zero.json"
        json_file.write_text(json.dumps(record), encoding="utf-8")

        # Create backup tar
        backup_path = backup_dir / "results_20240101_120000_abc123.tar.gz"
        with tarfile.open(backup_path, "w:gz") as tar:
            tar.add(json_file, arcname="results/test_model/dataset__test__zero.json")

        # Extract to new location
        dest = tmp_path / "dest"

        with patch("leaderboards.backup.BACKUP_ARCHIVE_ROOT", "results"):
            _extract_backup(archive=backup_path, dest=dest)

        # Verify tree structure is preserved
        extracted_file = dest / "test_model" / "dataset__test__zero.json"
        assert extracted_file.exists()
        assert json.loads(extracted_file.read_text()) == record

        # Verify no flat file at dest root
        flat_file = dest / "dataset__test__zero.json"
        assert not flat_file.exists()

    def test_restore_from_backup_understands_tree_layout(self, tmp_path: Path) -> None:
        """restore_from_backup_if_missing should check for tree layout .json files.

        Args:
            tmp_path:
                Temporary directory for files created by the test.
        """
        # Test 1: Empty dir should trigger restore
        target_empty = tmp_path / "empty"
        target_empty.mkdir()

        backup_dir = tmp_path / "backups"
        backup_dir.mkdir()

        # Create backup with tree structure
        source_backup = tmp_path / "source_backup"
        src_model = source_backup / "test_model"
        src_model.mkdir(parents=True)
        record = _create_eee_record(model_name="test_model")
        src_json = src_model / "dataset__test__zero.json"
        src_json.write_text(json.dumps(record), encoding="utf-8")

        backup_path = backup_dir / "results_20240101_120000_abc123.tar.gz"
        with tarfile.open(backup_path, "w:gz") as tar:
            tar.add(src_model, arcname="results/test_model")

        with (
            patch("leaderboards.backup.RESULTS_DIR", target_empty),
            patch("leaderboards.backup.BACKUPS_DIR", backup_dir),
        ):
            result = restore_from_backup_if_missing(target=target_empty)

        assert result is True
        # Verify tree was restored
        assert (target_empty / "test_model" / "dataset__test__zero.json").exists()

        # Test 2: Dir with tree files should NOT trigger restore
        with (
            patch("leaderboards.backup.RESULTS_DIR", target_empty),
            patch("leaderboards.backup.BACKUPS_DIR", backup_dir),
        ):
            result = restore_from_backup_if_missing(target=target_empty)
        assert result is False, "Should not restore when tree files exist"

    def test_validate_results_tree_invalid_json_fails(self, tmp_path: Path) -> None:
        """_validate_results should fail on invalid JSON in tree structure.

        Args:
            tmp_path:
                Temporary directory for files created by the test.
        """
        results_dir = tmp_path / "results"
        model_dir = results_dir / "test_model"
        model_dir.mkdir(parents=True)

        # Write invalid JSON
        json_file = model_dir / "dataset__test__zero.json"
        json_file.write_text("not valid json", encoding="utf-8")

        with patch("leaderboards.backup.RESULTS_DIR", results_dir):
            with pytest.raises(ValueError, match="structural issues"):
                _validate_results()

    def test_validate_results_with_tree_structure(self, tmp_path: Path) -> None:
        """_validate_results should sample JSON files from tree layout.

        Args:
            tmp_path:
                Temporary directory for files created by the test.
        """
        results_dir = tmp_path / "results"
        model_dir = results_dir / "test_model"
        model_dir.mkdir(parents=True)

        # Create JSON record in tree
        record = _create_eee_record(include_precious_metadata=False)
        json_file = model_dir / "dataset__test__zero.json"
        json_file.write_text(json.dumps(record), encoding="utf-8")

        with patch("leaderboards.backup.RESULTS_DIR", results_dir):
            # Should validate successfully
            _validate_results()

    def test_write_snapshot_preserves_tree_structure(self, tmp_path: Path) -> None:
        """_write_snapshot should tar the full tree structure, not flatten.

        Args:
            tmp_path:
                Temporary directory for files created by the test.
        """
        # Create tree structure
        source = tmp_path / "results"
        model_a_dir = source / "model_A"
        model_b_dir = source / "model_B"
        model_a_dir.mkdir(parents=True)
        model_b_dir.mkdir(parents=True)

        # Create JSON files in tree
        record1 = _create_eee_record(model_name="model_A")
        record2 = _create_eee_record(model_name="model_B")

        file1 = model_a_dir / "dataset__test__zero.json"
        file2 = model_b_dir / "dataset__val__few.json"
        file1.write_text(json.dumps(record1), encoding="utf-8")
        file2.write_text(json.dumps(record2), encoding="utf-8")

        backups_dir = tmp_path / "backups"
        backups_dir.mkdir()

        with (
            patch("leaderboards.backup.RESULTS_DIR", source),
            patch("leaderboards.backup.BACKUPS_DIR", backups_dir),
            patch("leaderboards.backup.BACKUPS_MAX_BYTES", 1024 * 1024 * 10),
        ):
            backup_path = _write_snapshot(source=source)

        assert backup_path is not None
        assert backup_path.exists()

        # Verify the tar preserves tree structure
        with tarfile.open(backup_path, "r:gz") as tar:
            names = tar.getnames()
            # Should have entries like "results/model_A/..." not flattened
            assert any("model_A" in n for n in names)
            assert any("model_B" in n for n in names)
            # Should NOT have flat structure at root
            assert not any(n == "dataset__test__zero.json" for n in names)

    def test_write_snapshot_skips_identical_tree_content(self, tmp_path: Path) -> None:
        """_write_snapshot should skip if tree content hash matches.

        Args:
            tmp_path:
                Temporary directory for files created by the test.
        """
        source = tmp_path / "results"
        model_dir = source / "test_model"
        model_dir.mkdir(parents=True)

        record = _create_eee_record(model_name="test_model")
        json_file = model_dir / "dataset__test__zero.json"
        json_file.write_text(json.dumps(record), encoding="utf-8")

        backups_dir = tmp_path / "backups"
        backups_dir.mkdir()

        # First backup
        with (
            patch("leaderboards.backup.RESULTS_DIR", source),
            patch("leaderboards.backup.BACKUPS_DIR", backups_dir),
            patch("leaderboards.backup.BACKUPS_MAX_BYTES", 1024 * 1024 * 10),
        ):
            first_backup = _write_snapshot(source=source)

        assert first_backup is not None

        # Second call with unchanged content should return None
        with (
            patch("leaderboards.backup.RESULTS_DIR", source),
            patch("leaderboards.backup.BACKUPS_DIR", backups_dir),
            patch("leaderboards.backup.BACKUPS_MAX_BYTES", 1024 * 1024 * 10),
        ):
            second_backup = _write_snapshot(source=source)

        assert second_backup is None  # Skipped because hash matches


class TestValidateProcessedResults:
    """Tests for validate_eee_record requiring precious metadata."""

    def test_processed_record_missing_precious_metadata_fails(self) -> None:
        """Processed record missing precious metadata fails validation."""
        record = _create_eee_record(include_precious_metadata=False)
        with pytest.raises(ValueError, match="missing precious metadata"):
            validate_eee_record(record)

    def test_processed_record_non_bool_precious_metadata_fails(self) -> None:
        """Processed record with non-boolean precious metadata fails validation."""
        record = _create_eee_record(include_precious_metadata=True)
        record["model_info"]["additional_details"]["commercially_licensed"] = "yes"
        with pytest.raises(ValueError, match="non-boolean precious metadata"):
            validate_eee_record(record)

    def test_processed_record_with_precious_metadata_passes(self) -> None:
        """Processed record with all precious metadata passes validation."""
        record = _create_eee_record(include_precious_metadata=True)
        # Should not raise
        validate_eee_record(record)


class TestValidateResultsRaw:
    """Tests for _validate_results with raw results (missing precious metadata)."""

    def test_empty_results_dir_fails(self, temp_results_dir: Path) -> None:
        """Empty results directory should raise FileNotFoundError.

        Args:
            temp_results_dir:
                Temp results dir supplied to the test.
        """
        with patch("leaderboards.backup.RESULTS_DIR", temp_results_dir):
            with pytest.raises(FileNotFoundError, match="No result files found"):
                _validate_results()

    def test_invalid_json_rejected(self, temp_results_dir: Path) -> None:
        """Invalid JSON raises ValueError during validation (strict=True).

        Args:
            temp_results_dir:
                Temp results dir supplied to the test.
        """
        model_dir = temp_results_dir / "test_model"
        model_dir.mkdir()
        json_file = model_dir / "dataset__test__zero.json"
        json_file.write_text("not valid json", encoding="utf-8")

        with patch("leaderboards.backup.RESULTS_DIR", temp_results_dir):
            with pytest.raises(ValueError, match="structural issues"):
                _validate_results()

    def test_missing_eee_envelope_fails(self, temp_results_dir: Path) -> None:
        """Missing EEE envelope structure should raise ValueError.

        Args:
            temp_results_dir:
                Temp results dir supplied to the test.
        """
        model_dir = temp_results_dir / "test_model"
        model_dir.mkdir()
        json_file = model_dir / "dataset__test__zero.json"
        # Valid JSON but missing EEE structure
        bad_record = {"foo": "bar"}
        json_file.write_text(json.dumps(bad_record), encoding="utf-8")

        with patch("leaderboards.backup.RESULTS_DIR", temp_results_dir):
            with pytest.raises(ValueError, match="structural issues"):
                _validate_results()

    def test_nonexistent_results_dir_fails(self, tmp_path: Path) -> None:
        """Non-existent results directory should raise FileNotFoundError.

        Args:
            tmp_path:
                Temporary directory for files created by the test.
        """
        nonexistent = tmp_path / "nonexistent"
        with patch("leaderboards.backup.RESULTS_DIR", nonexistent):
            with pytest.raises(FileNotFoundError, match="Results directory not found"):
                _validate_results()

    def test_only_invalid_json_all_files_empty_fails(
        self, temp_results_dir: Path
    ) -> None:
        """If all files have only invalid JSON, validation raises ValueError.

        With strict=True, invalid JSON is rejected rather than silently skipped.

        Args:
            temp_results_dir:
                Temp results dir supplied to the test.
        """
        model_dir = temp_results_dir / "test_model"
        model_dir.mkdir()
        json_file = model_dir / "dataset__test__zero.json"
        json_file.write_text("not valid json", encoding="utf-8")

        with patch("leaderboards.backup.RESULTS_DIR", temp_results_dir):
            with pytest.raises(ValueError, match="structural issues"):
                _validate_results()

    def test_raw_results_without_precious_metadata_pass(
        self, temp_results_dir: Path
    ) -> None:
        """Raw results without precious metadata should pass backup validation.

        Args:
            temp_results_dir:
                Temp results dir supplied to the test.
        """
        # Create a result file in tree structure (one record per file)
        record = _create_eee_record(include_precious_metadata=False)
        model_dir = temp_results_dir / "test_model"
        model_dir.mkdir()
        json_file = model_dir / "dataset__test__zero.json"
        json_file.write_text(json.dumps(record), encoding="utf-8")

        # Patch RESULTS_DIR to use our temp directory
        with patch("leaderboards.backup.RESULTS_DIR", temp_results_dir):
            # Should not raise
            _validate_results()


@pytest.fixture
def temp_results_dir(tmp_path: Path) -> Path:
    """Create a temporary results directory structure.

    Args:
        tmp_path:
            Pytest temporary path fixture.

    Returns:
        Path to the temporary results directory.
    """
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    return results_dir
