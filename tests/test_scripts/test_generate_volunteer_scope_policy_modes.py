"""Public JSON policy generation modes preserve existing files."""

from pathlib import Path

import pytest

from src.scripts import generate_volunteer_scope_policy as module


@pytest.mark.parametrize(
    "mode,state,expected",
    [
        ("--check", "current", 0),
        ("--check", "stale", 1),
        ("--check", "missing", 1),
        ("--dry-run", "missing", 0),
        ("--dry-run", "stale", 0),
    ],
)
def test_read_only_policy_modes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mode: str,
    state: str,
    expected: int,
) -> None:
    """Check and preview modes never mutate or create policy output.

    Args:
        monkeypatch:
            Replace expensive policy discovery with a deterministic document.
        tmp_path:
            Isolated output directory.
        mode:
            Read-only command mode.
        state:
            Existing output state.
        expected:
            Required process status.
    """
    policy: dict[str, object] = {
        "policy_version": "volunteer-scope/1.0.0",
        "policies": [],
    }
    monkeypatch.setattr(module, "build_policy", lambda **_: policy)
    monkeypatch.setattr(module, "official_pairs", lambda: set())
    output = tmp_path / "scope-policy.json"
    original = module.encode_policy(policy) if state == "current" else b"stale\n"
    if state != "missing":
        output.write_bytes(original)
    assert (
        module.main(["--output", str(output), mode, "--version", "1.0.0"]) == expected
    )
    if state == "missing":
        assert not output.exists()
    else:
        assert output.read_bytes() == original
