"""Tests for the `caching_utils` module."""

from euroeval.caching_utils import cache_arguments


def test_cache_arguments_distinguishes_keyword_names() -> None:
    """Test that keyword arguments with the same values but names are not mixed."""

    @cache_arguments()
    def pair(first: int = 0, second: int = 0) -> tuple[int, int]:
        return first, second

    assert pair(first=1) == (1, 0)
    assert pair(second=1) == (0, 1)


def test_cache_arguments_reuses_cached_result() -> None:
    """Test that repeated calls with the same arguments hit the cache."""
    calls: list[int] = []

    @cache_arguments()
    def double(value: int) -> int:
        calls.append(value)
        return 2 * value

    assert double(value=2) == 4
    assert double(value=2) == 4
    assert calls == [2]


def test_cache_arguments_separates_positional_tuples_and_keywords() -> None:
    """Test that tuple positional arguments do not collide with keyword pairs."""

    @cache_arguments()
    def pair(first: object = 0, second: object = 0) -> tuple[object, object]:
        return first, second

    assert pair(("second", 1)) == (("second", 1), 0)
    assert pair(second=1) == (0, 1)
