"""Tests for trusted volunteer scope policy behaviour."""

import json

import pytest
from fastapi import HTTPException

from euroeval_api.policy import expected_scope, language_group


@pytest.fixture
def checked_version(monkeypatch: pytest.MonkeyPatch) -> str:
    """Select the checked-in release without inheriting a service policy override.

    Args:
        monkeypatch:
            Isolated test environment.

    Returns:
        EuroEval version carried by the checked-in policy.
    """
    monkeypatch.delenv("VOLUNTEER_SCOPE_POLICY_JSON", raising=False)
    return "0.0.0"


@pytest.mark.parametrize("conflicting", [False, True])
def test_duplicate_scopes_compare_identity_and_task_sets(
    monkeypatch: pytest.MonkeyPatch, conflicting: bool
) -> None:
    """Equivalent legacy scopes can be reordered, but conflicting work is refused.

    Args:
        monkeypatch: Isolated trusted policy configuration.
        conflicting: Whether one entry requires a different dataset.
    """
    alternatives = [['["x",true,true]', '["y",true,true]'], ['["z",false,false]']]
    entry = {
        "model_type": "encoder",
        "language": "en",
        "language_group": "English",
        "allowed_identity_suffix_sets": alternatives,
        "task_groups": ["classification", "question_answering"],
    }
    duplicate = {
        **entry,
        "euroeval_version": "18.4.0",
        "allowed_identity_suffix_sets": [items[::-1] for items in alternatives[::-1]],
        "task_groups": ["question_answering", "classification"],
    }
    if conflicting:
        duplicate["allowed_identity_suffix_sets"] = [['["different",true,true]']]
    monkeypatch.setenv(
        "VOLUNTEER_SCOPE_POLICY_JSON",
        json.dumps({"policy_version": "legacy", "policies": [entry, duplicate]}),
    )
    if conflicting:
        with pytest.raises(HTTPException) as error:
            expected_scope(
                euroeval_version="18.6.0.dev0", model_type="encoder", language="en"
            )
        assert error.value.status_code == 503
    else:
        scope = expected_scope(
            euroeval_version="18.6.0.dev0", model_type="encoder", language="en"
        )
        assert scope["allowed_identity_suffix_sets"] == alternatives


def test_expected_scope_accepts_a_different_release_label(checked_version: str) -> None:
    """Scope selection is independent of release labels while results stay isolated.

    Args:
        checked_version:
            Checked-in policy release.
    """
    scope = expected_scope(checked_version, "encoder", "no")
    scope["task_groups"].clear()
    assert expected_scope(checked_version, "encoder", "no")["task_groups"]


def test_grouped_variants_require_an_exact_trusted_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Language aliases share a group but cannot inherit another language's scope.

    Args:
        monkeypatch:
            Isolated trusted policy override.
    """
    suffix = '["norec",true,false]'
    policy = {
        "policy_version": "test",
        "policies": [
            {
                "euroeval_version": "1",
                "model_type": "encoder",
                "language": "no",
                "language_group": language_group(language="no"),
                "allowed_identity_suffix_sets": [[suffix]],
                "task_groups": ["classification"],
                "warnings": [],
            }
        ],
    }
    monkeypatch.setenv("VOLUNTEER_SCOPE_POLICY_JSON", json.dumps(policy))
    assert (
        language_group(language="nb")
        == language_group(language="nn")
        == language_group(language="no")
    )
    assert (
        language_group(language="pt-br")
        == language_group(language="pt-pt")
        == language_group(language="pt")
    )
    scope = expected_scope(euroeval_version="1", model_type="encoder", language="no")
    assert scope["allowed_identity_suffix_sets"] == [[suffix]]
    with pytest.raises(HTTPException) as error:
        expected_scope(euroeval_version="1", model_type="encoder", language="nb")
    assert error.value.status_code == 422


@pytest.mark.parametrize("reordered", [False, True])
def test_override_rejects_duplicate_identity_alternative(
    monkeypatch: pytest.MonkeyPatch, reordered: bool
) -> None:
    """Duplicate alternatives fail regardless of identity order.

    Args:
        monkeypatch:
            Isolated trusted policy override.
        reordered:
            Whether the duplicate lists identities in reverse order.
    """
    suffixes = ['["x",true,true]', '["y",true,true]']
    policy = {
        "policy_version": "test",
        "policies": [
            {
                "euroeval_version": "1",
                "model_type": "encoder",
                "language": "en",
                "language_group": "English",
                "allowed_identity_suffix_sets": [
                    suffixes,
                    suffixes[::-1] if reordered else suffixes[:],
                ],
                "task_groups": ["classification"],
                "warnings": [],
            }
        ],
    }
    monkeypatch.setenv("VOLUNTEER_SCOPE_POLICY_JSON", json.dumps(policy))
    with pytest.raises(HTTPException) as error:
        expected_scope("1", "encoder", "en")
    assert error.value.status_code == 503
