"""Review historical ISO-code scope evidence without migrating its bytes."""

from __future__ import annotations

import json
import typing as t
from pathlib import Path

import pytest

from euroeval_worker.review_models import ReviewError
from euroeval_worker.review_storage import BucketApi, BucketStore
from euroeval_worker.review_validation import validate_manifest
from tests.test_volunteer_review import FakeHfApi


@pytest.mark.parametrize("runtime_plan", [False, True])
@pytest.mark.parametrize("group", ["da", "sv"])
def test_historical_iso_scope_preserves_language_checks(
    runtime_plan: bool, group: str
) -> None:
    """Historical scopes survive review, but another language's code does not.

    Args:
        runtime_plan: Whether the historical worker also froze its applicable plan.
        group: Matching historical code or a different code in the same group.
    """
    fixture = json.loads(
        (
            Path(__file__).parent / "fixtures/historical_volunteer_manifest.json"
        ).read_bytes()
    )
    manifest = fixture["manifest"]
    manifest["language_group"] = group
    manifest["expected_scope"]["language_group"] = group
    if not runtime_plan:
        manifest.pop("applicable_identity_suffixes")
    api = FakeHfApi()
    path = manifest["results"][0]["path"]
    content = fixture["record_json"].encode()
    api.files[("private/staging", path)] = content
    store = BucketStore(
        api=t.cast(BucketApi, api), token="fixture", staging_bucket="private/staging"
    )
    if group != "da":
        with pytest.raises(ReviewError):
            validate_manifest(manifest=manifest, store=store)
    else:
        report = validate_manifest(manifest=manifest, store=store)
        assert report.expected_identities == (
            ("org/model", "angry-tweets", False, False),
        )
        assert report.records[0].content == content
        assert report.provenance["language_group"] == "da"
    assert api.uploads == []
