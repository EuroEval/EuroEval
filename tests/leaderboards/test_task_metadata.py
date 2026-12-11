"""Tests for the `leaderboards.task_metadata` module."""

from types import SimpleNamespace

import pytest

from leaderboards import task_metadata
from leaderboards.constants import LEADERBOARD_TASKS
from leaderboards.enums import LeaderboardCategory
from leaderboards.task_metadata import (
    all_dataset_names,
    category_includes_task,
    official_datasets_for_language,
    task_category,
)


def test_all_models_includes_only_sequence_and_multiple_choice() -> None:
    """All Models includes its encoder-compatible task groups."""
    assert category_includes_task(
        LeaderboardCategory.ALL_MODELS, "sentiment-classification"
    )
    assert category_includes_task(LeaderboardCategory.ALL_MODELS, "knowledge")
    assert not category_includes_task(
        LeaderboardCategory.ALL_MODELS, "named-entity-recognition"
    )
    assert not category_includes_task(
        LeaderboardCategory.ALL_MODELS, "reading-comprehension"
    )


def test_category_includes_task_all_models_only_scores_nlu() -> None:
    """all_models only scores tasks whose task group is an NLU group."""
    assert category_includes_task(
        category=LeaderboardCategory.ALL_MODELS, task="sentiment-classification"
    )
    assert not category_includes_task(
        category=LeaderboardCategory.ALL_MODELS, task="summarization"
    )


def test_category_includes_task_chat_includes_everything() -> None:
    """The chat category scores every task unconditionally, orthogonal or not."""
    assert category_includes_task(
        category=LeaderboardCategory.CHAT, task="multiple-choice-stereotype-bias"
    )
    assert category_includes_task(
        category=LeaderboardCategory.CHAT, task="european-values"
    )


def test_category_includes_task_generative_excludes_instruct_exclusive() -> None:
    """Generative drops instruct-exclusive tasks."""
    assert not category_includes_task(
        category=LeaderboardCategory.GENERATIVE, task="instruction-following"
    )


def test_category_includes_task_orthogonal_tasks_on_chat_and_generative() -> None:
    """Orthogonal tasks show on Chat and Generative, but not other categories."""
    for task in ("hallucination", "european-values"):
        assert category_includes_task(category=LeaderboardCategory.CHAT, task=task)
        assert category_includes_task(
            category=LeaderboardCategory.GENERATIVE, task=task
        )
        assert not category_includes_task(
            category=LeaderboardCategory.ALL_MODELS, task=task
        )
        assert not category_includes_task(
            category=LeaderboardCategory.UNDERSTANDING, task=task
        )


def test_dataset_sources_omits_blank_sources_but_maps_valid_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only non-blank string sources are available for split-size lookups.

    Args:
        monkeypatch:
            Pytest fixture for replacing dependencies during the test.
    """
    configs = (
        SimpleNamespace(name="speed", source=""),
        SimpleNamespace(name="whitespace", source=" \t\n"),
        SimpleNamespace(name="conll-nl", source="EuroEval/conll-nl-mini"),
    )
    monkeypatch.setattr(task_metadata, "_iter_all_dataset_configs", lambda: configs)
    task_metadata.dataset_sources.cache_clear()
    try:
        assert task_metadata.dataset_sources() == {"conll-nl": "EuroEval/conll-nl-mini"}
    finally:
        task_metadata.dataset_sources.cache_clear()


def test_hallucination_is_included_in_leaderboard_dataset_selection() -> None:
    """Official RAGTruth results are available to chat leaderboards."""
    assert "hallucination" in LEADERBOARD_TASKS
    assert "ragtruth-da" in official_datasets_for_language("danish")["hallucination"]


def test_swedish_summarisation_is_held_out_from_leaderboards() -> None:
    """Swedish summarisation remains held out pending enough evaluations."""
    datasets = official_datasets_for_language("swedish")

    assert "summarization" not in datasets
    assert "swedn" not in all_dataset_names()


def test_task_category_european_values_is_exempt_from_instruct_exclusive() -> None:
    """european-values is restricted to instruction-tuned/reasoning models too.

    But its ``ORTHOGONAL_TASKS`` membership keeps it out of the
    "instruct_exclusive" classification here (that classification only
    drives the generative/all_models nlu/nlg split); which categories
    actually show orthogonal tasks is handled separately in
    ``category_includes_task``.
    """
    assert task_category("european-values") == "nlg"


def test_task_category_instruct_only_tasks_are_instruct_exclusive() -> None:
    """Tasks restricted to instruction-tuned/reasoning models are instruct-exclusive."""
    assert task_category("instruction-following") == "instruct_exclusive"
    assert task_category("tool-calling") == "instruct_exclusive"


def test_task_category_plain_nlg_task() -> None:
    """A task open to base models, outside the NLU task groups, is "nlg"."""
    assert task_category("summarization") == "nlg"


def test_task_category_plain_nlu_task() -> None:
    """A task open to base models, in an NLU task group, classifies as "nlu"."""
    assert task_category("sentiment-classification") == "nlu"


def test_task_category_stereotype_bias_is_instruct_exclusive() -> None:
    """A task restricted to instruction-tuned/reasoning models and not orthogonal.

    Such a task is classified as instruct-exclusive.
    """
    assert task_category("multiple-choice-stereotype-bias") == "instruct_exclusive"


def test_translation_is_excluded_from_leaderboard_dataset_selection() -> None:
    """Translation remains outside the leaderboard task list for now."""
    assert "translation" not in LEADERBOARD_TASKS
    assert "translation" not in official_datasets_for_language("bulgarian")


def test_understanding_includes_classification_qa_and_multiple_choice() -> None:
    """Understanding covers eligible NLU and multiple-choice tasks."""
    for task in (
        "sentiment-classification",
        "named-entity-recognition",
        "reading-comprehension",
        "knowledge",
    ):
        assert category_includes_task(LeaderboardCategory.UNDERSTANDING, task)
    assert not category_includes_task(
        LeaderboardCategory.UNDERSTANDING, "summarization"
    )
    assert not category_includes_task(
        LeaderboardCategory.UNDERSTANDING, "instruction-following"
    )
    assert not category_includes_task(
        LeaderboardCategory.UNDERSTANDING, "multiple-choice-stereotype-bias"
    )
