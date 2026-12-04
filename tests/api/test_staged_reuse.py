"""Staged checkpoint reuse rejects sources with either rejection signal."""

import hashlib
import json
import typing as t
from urllib.parse import unquote

import httpx
import pytest

from euroeval_api.coverage import narrow_coverage
from euroeval_api.markers import (
    VolunteerMarker,
    render_volunteer_marker,
    sign_volunteer_marker,
)
from euroeval_api.policy import TrustedScope

MODEL = "org/model"
REVISION = "a" * 40
SOURCE = "source-submission"
ISSUE = 123
SUFFIX = '["dataset",true,true]'
ALTERNATIVES = [[SUFFIX, '["other",true,true]']]


@pytest.mark.anyio
@pytest.mark.parametrize("rejection", ["clean", "marker", "decision"])
async def test_staged_checkpoint_reuse_requires_unrejected_source(
    monkeypatch: pytest.MonkeyPatch, rejection: str
) -> None:
    """Reuse a verified checkpoint across versions and revisions unless rejected.

    Args:
        monkeypatch: Isolates server-owned staging and marker credentials.
        rejection: Source rejection state to exercise.
    """
    monkeypatch.setenv("HF_STAGING_BUCKET", "private-bucket")
    monkeypatch.setenv("HF_TOKEN", "test-token")
    monkeypatch.setenv("GITHUB_TOKEN", "test-github-token")
    monkeypatch.setenv("VOLUNTEER_MARKER_SECRET", "test-secret")

    result_record = {
        "schema_version": "0.3.0",
        "model_info": {"id": MODEL, "revision": "b" * 40},
        "eval_library": {
            "name": "euroeval",
            "version": "0.1.0",
            "additional_details": {
                "dataset": "dataset",
                "validation_split": True,
                "few_shot": True,
            },
        },
        "evaluation_results": [{"metric": "score", "value": 0.5}],
    }
    raw_result = json.dumps(result_record).encode()
    digest = hashlib.sha256(raw_result).hexdigest()
    source_path = f"volunteer/submissions/{SOURCE}/results/{digest}.json"
    model_hash = hashlib.sha256(MODEL.encode()).hexdigest()
    checkpoint_prefix = f"volunteer/checkpoints/{model_hash}"
    checkpoint_path = f"{checkpoint_prefix}/{SOURCE}/{digest}.json"
    identity = json.dumps([MODEL, "dataset", True, True], separators=(",", ":"))
    checkpoint = {
        "path": source_path,
        "source_submission": SOURCE,
        "digest": digest,
        "identity": identity,
        "failed": 0,
        "model_id": MODEL,
        "language": "en",
        "issue_number": ISSUE,
        "verified_contributor": "volunteer",
        "euroeval_version": "0.1.0",
        "worker_version": "0.1.0",
        "image": "sha256:image",
        "lease": {},
    }
    raw_checkpoint = json.dumps(checkpoint, sort_keys=True).encode()
    marker: VolunteerMarker = {
        "protocol_version": "volunteer-worker/v1",
        "coordinator": "broker",
        "submission": "submitted",
        "leases": [],
        "submissions": [
            {
                "submission_id": SOURCE,
                "language": "en",
                "manifest_path": f"volunteer/submissions/{SOURCE}/manifest.json",
                "submitted_at": "2025-01-01T00:00:00Z",
                "verified_contributor": "volunteer",
                "result_count": 1,
                "status": "rejected" if rejection == "marker" else "submitted",
            }
        ],
    }
    signed = sign_volunteer_marker(issue_number=ISSUE, marker=marker)
    issue_body = (
        "### Model ID\norg/model\n\n"
        "### Languages\n- [x] English\n\n" + render_volunteer_marker(signed)
    )
    decision_path = f"volunteer/decisions/{SOURCE}/decision.json"
    decision_raw = json.dumps(
        {
            "artifact": "volunteer-review-decision/v1",
            "submission_id": SOURCE,
            "issue_number": ISSUE,
            "outcome": "rejected",
        },
        sort_keys=True,
    ).encode()

    def respond(request: httpx.Request) -> httpx.Response:
        """Serve the mocked staging and issue API endpoints.

        Returns:
            Response for the requested mocked endpoint.
        """
        if request.url.host == "api.github.com":
            return httpx.Response(
                200, json={"title": "[EuroEval] evaluation", "body": issue_body}
            )
        if request.url.path.startswith("/api/buckets/private-bucket/tree/"):
            prefix = unquote(request.url.path.rsplit("/tree/", 1)[1])
            if prefix == checkpoint_prefix:
                return httpx.Response(
                    200, json=[{"type": "file", "path": checkpoint_path}]
                )
            if prefix == f"volunteer/decisions/{SOURCE}" and rejection == "decision":
                decision_digest = hashlib.sha256(decision_raw).hexdigest()
                path = f"volunteer/decisions/{SOURCE}/{decision_digest}.json"
                return httpx.Response(200, json=[{"type": "file", "path": path}])
            return httpx.Response(404)
        if request.url.path.startswith("/buckets/private-bucket/resolve/"):
            path = unquote(request.url.path.split("/resolve/", 1)[1])
            objects = {
                checkpoint_path: raw_checkpoint,
                source_path: raw_result,
                decision_path: decision_raw,
            }
            # Decisions are content-addressed by their exact bytes.
            if path in objects:
                return httpx.Response(200, content=objects[path])
            if path.endswith(".json") and path.startswith(
                f"volunteer/decisions/{SOURCE}/"
            ):
                return httpx.Response(200, content=decision_raw)
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        result = await narrow_coverage(
            http=client,
            scope=t.cast(TrustedScope, {"allowed_identity_suffix_sets": ALTERNATIVES}),
            model_id=MODEL,
            revision=REVISION,
            requested_version="9.9.9",
        )

    assert result["covered_identity_suffixes"] == (
        [SUFFIX] if rejection == "clean" else []
    )
    assert result["allowed_identity_suffix_sets"] == ALTERNATIVES
    assert result["original_identity_suffix_sets"] == ALTERNATIVES
