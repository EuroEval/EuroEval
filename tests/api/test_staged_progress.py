"""Public progress reconciliation behavior."""

from euroeval_api.progress import language_name


def test_progress_uses_full_language_name() -> None:
    """Progress-facing names should be understandable without queue codes."""
    assert language_name(language="da") == "Danish"
