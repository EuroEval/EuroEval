"""Shared fixtures for the leaderboard tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from euroeval.canary_evidence import CANARY_PRIVATE_DIR_ENV


@pytest.fixture(autouse=True)
def isolated_canary_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep leaderboard tests away from the maintainer's private canary files.

    Args:
        tmp_path: Temporary directory for this test's private state.
        monkeypatch: Fixture for isolating environment variables.
    """
    monkeypatch.setenv(CANARY_PRIVATE_DIR_ENV, str(tmp_path / "private-canaries"))
    monkeypatch.delenv("EUROEVAL_CANARY_REPORT_PATH", raising=False)


@pytest.fixture(autouse=True)
def no_real_jottacloud_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail loudly rather than touch a real Jottacloud account.

    Backing up results shells out to an installed ``jotta-cli``, which uploads
    into the Archive configured on the machine running the tests. That is not
    sandboxable and not free: an unstubbed call uploads fixture data to whoever
    happens to be logged in, and waits minutes for jottad to accept it. Tests
    that exercise archiving stub ``subprocess.run`` themselves; every other
    test is protected here.

    Args:
        monkeypatch:
            Pytest fixture for replacing dependencies during the test.
    """

    def refuse(*args: object, **kwargs: object) -> None:
        """Refuse for this test.

        Args:
            args:
                Args supplied to the test.
            kwargs:
                Kwargs supplied to the test.

        Raises:
            AssertionError:
                If the simulated operation fails.
        """
        raise AssertionError(
            "a test invoked the real Jottacloud client; stub "
            "leaderboards.backup.subprocess.run or _archive_offsite"
        )

    monkeypatch.setattr("leaderboards.backup.subprocess.run", refuse)


@pytest.fixture(autouse=True)
def publication_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep publication tests independent of host credentials.

    Args:
        monkeypatch: Fixture setting a test-only Hugging Face token.
    """
    monkeypatch.setenv("HF_TOKEN", "test-token")
