"""Tests for IFEval sentence-count constraints."""

import pytest

from euroeval.metrics.ifeval.constraints import ALL_CONSTRAINTS
from euroeval.nltk_utils import ensure_nltk_packages


@pytest.fixture(scope="module", autouse=True)
def sentence_tokenizer(tmp_path_factory: pytest.TempPathFactory) -> None:
    """Provision Punkt so sentence tests also work without cached NLTK data.

    Args:
        tmp_path_factory: Factory for an isolated NLTK data directory.
    """
    ensure_nltk_packages(
        cache_dir=tmp_path_factory.mktemp("sentence-tokenizer"), packages=["punkt_tab"]
    )


@pytest.mark.parametrize(
    "constraint_name,arguments",
    [
        ("length_constraints:number_sentences", {}),
        ("es:length_constraints:number_sentences", {}),
        ("ca:length_constraints:number_sentences", {}),
        ("length_constraints:number_sentences_with_language", {"language": "english"}),
    ],
)
@pytest.mark.parametrize("num_sentences,expected", [(0, False), (1, True), (2, False)])
def test_english_sentence_constraints_accept_exactly(
    constraint_name: str, arguments: dict[str, str], num_sentences: int, expected: bool
) -> None:
    """English registrations compare exact sentence counts correctly.

    Args:
        constraint_name: The registered sentence-count constraint.
        arguments: Additional arguments required by the constraint.
        num_sentences: The required number of sentences.
        expected: Whether the response satisfies the constraint.
    """
    constraint = ALL_CONSTRAINTS[constraint_name]
    result = constraint(
        response="One sentence.",
        num_sentences=num_sentences,
        relation="exactly",
        **arguments,
    )
    assert result is expected


@pytest.mark.parametrize(
    "constraint_name,arguments,less_than,at_least",
    [
        ("length_constraints:number_sentences", {}, "less than", "at least"),
        ("es:length_constraints:number_sentences", {}, "less than", "at least"),
        ("ca:length_constraints:number_sentences", {}, "less than", "at least"),
        ("fr:length_constraints:number_sentences", {}, "moins de", "au moins"),
        (
            "length_constraints:number_sentences_with_language",
            {"language": "english"},
            "less than",
            "at least",
        ),
    ],
)
def test_sentence_constraints_preserve_existing_relations(
    constraint_name: str, arguments: dict[str, str], less_than: str, at_least: str
) -> None:
    """Strict and inclusive sentence-count comparisons retain their meaning.

    Args:
        constraint_name: The registered sentence-count constraint.
        arguments: Additional arguments required by the constraint.
        less_than: The registration's strict upper-bound relation.
        at_least: The registration's inclusive lower-bound relation.
    """
    constraint = ALL_CONSTRAINTS[constraint_name]
    for relation, num_sentences, expected in [
        (less_than, 1, False),
        (less_than, 2, True),
        (at_least, 1, True),
        (at_least, 2, False),
    ]:
        assert (
            constraint(
                response="One sentence.",
                num_sentences=num_sentences,
                relation=relation,
                **arguments,
            )
            is expected
        )
