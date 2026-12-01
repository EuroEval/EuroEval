"""Tests for progress displays around opaque work."""

from __future__ import annotations

import pytest

from leaderboards.progress import action_progress


def test_action_progress_preserves_action_exception(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The progress display closes while the original error propagates.

    Raises:
        RuntimeError: The expected failure from the wrapped action.
    """
    with pytest.raises(RuntimeError, match="operation failed"):
        with action_progress(description="Waiting for archive"):
            raise RuntimeError("operation failed")

    assert "Waiting for archive" in capsys.readouterr().err


def test_action_progress_shows_elapsed_without_completion_percentage(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An opaque action has an elapsed display without a false total."""
    with action_progress(description="Waiting for archive"):
        pass

    output = capsys.readouterr().err
    assert "Waiting for archive" in output
    assert "%" not in output
