"""Tests for IFEval sentence-count constraints."""

import pytest

from euroeval.metrics.ifeval.constraints import ALL_CONSTRAINTS


@pytest.mark.parametrize(
    "constraint_name,arguments",
    [
        ("length_constraints:number_sentences", {}),
        ("es:length_constraints:number_sentences", {}),
        ("ca:length_constraints:number_sentences", {}),
        ("length_constraints:number_sentences_with_language", {"language": "english"}),
    ],
)
@pytest.mark.parametrize("num_sentences,expected", [(1, True), (2, False)])
def test_english_sentence_constraints_accept_exactly(
    constraint_name: str, arguments: dict[str, str], num_sentences: int, expected: bool
) -> None:
    """English registrations compare exact sentence counts correctly."""
    constraint = ALL_CONSTRAINTS[constraint_name]
    result = constraint(
        response="One sentence.",
        num_sentences=num_sentences,
        relation="exactly",
        **arguments,
    )
    assert result is expected
