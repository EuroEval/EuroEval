"""Runtime plan admission and completeness through public worker routes."""

from __future__ import annotations

import asyncio
import hashlib
import json
import typing as t
from dataclasses import dataclass

import httpx
import pytest
from conftest import AppGrantProvider
from huggingface_hub import HfApi
from redis.asyncio import Redis

from euroeval_api.app import create_app
from euroeval_api.dependencies import PROTOCOL_VERSION
from euroeval_api.github import GithubIssue
from euroeval_api.leases import Lease
from euroeval_api.markers import replace_volunteer_marker, sign_volunteer_marker
from euroeval_api.state import put_lease, save_lease

LATVIAN = '["sentiment-lv",false,false]'
OTHER = '["reading-lv",true,null]'


@dataclass
class RuntimeWorker:
    """Authenticated public client and its simulated provider state."""

    client: httpx.AsyncClient
    lease: Lease
    issue: GithubIssue
    uploads: dict[str, bytes]
    canonical: dict[str, object]

    async def post(self, route: str, **fields: object) -> httpx.Response:
        """Submit a public worker request.

        Args:
            route: Worker route name.
            fields: Protocol fields overriding the default lease identifier.

        Returns:
            Public route response.
        """
        return await self.client.post(
            f"/api/worker/{route}",
            json={
                "protocol_version": PROTOCOL_VERSION,
                "lease_id": self.lease["lease_id"],
                **fields,
            },
        )

    def upload_fields(self, suffix: str) -> dict[str, object]:
        """Build a valid ordinary EEE record using runtime-selected identity flags.

        Args:
            suffix: Dataset, split and shot identity.

        Returns:
            Exact result-upload fields and UTF-8 digest.
        """
        dataset, split, shot = json.loads(suffix)
        record = {
            "schema_version": "0.3.0",
            "model_info": {"id": "org/model", "revision": "main"},
            "eval_library": {
                "name": "euroeval",
                "version": "99.0.0",
                "additional_details": {
                    "dataset": dataset,
                    "task": "sentiment-classification",
                    "languages": ["lv"],
                    "validation_split": split,
                    "few_shot": shot,
                    "raw_results": [{"failed_instances": []}],
                },
            },
            "evaluation_results": [
                {
                    "evaluation_name": "accuracy",
                    "score_details": {"score": 0.8},
                    "source_data": {"dataset_name": dataset},
                    "metric_config": {"lower_is_better": False},
                }
            ],
        }
        raw = json.dumps(record)
        fields = {
            key: self.lease[key]
            for key in (
                "issue_number",
                "language",
                "model_id",
                "model_revision",
                "euroeval_version",
                "image_digest",
                "worker_version",
            )
        }
        return {
            **fields,
            "record_json": raw,
            "digest": hashlib.sha256(raw.encode()).hexdigest(),
        }


@pytest.fixture
async def runtime_worker(
    native_redis_client: Redis,
    valid_app_configuration: None,
    app_grant_provider: AppGrantProvider,
    monkeypatch: pytest.MonkeyPatch,
) -> t.AsyncIterator[RuntimeWorker]:
    """Provide a legacy lease whose old validation-only scope is no longer binding.

    Args:
        native_redis_client: Disposable real Redis instance.
        valid_app_configuration: Complete synthetic GitHub App settings.
        app_grant_provider: Stateful installation and retained user authority.
        monkeypatch: Isolated provider configuration and official upload adapter.

    Yields:
        Public worker client backed by a signed issue and captured staging bytes.
    """
    monkeypatch.setenv("VOLUNTEER_MARKER_SECRET", "runtime-marker")
    monkeypatch.setenv("GITHUB_TOKEN", "runtime-github")
    monkeypatch.setenv("HF_STAGING_BUCKET", "runtime/staging")
    monkeypatch.setenv("HF_TOKEN", "runtime-hf")
    credential = "runtime-worker"
    await app_grant_provider.retain(
        redis=native_redis_client, credential=credential, contributor="Alice"
    )
    lease = Lease(
        lease_id="runtime-lease",
        issue_number=42,
        language="lv",
        worker="worker",
        contributor="Alice",
        ownership_mode="public",
        expires_at="2099-01-01T00:00:00Z",
        model_id="org/model",
        model_revision="main",
        model_type="encoder",
        model_metadata={
            "model_type": "encoder",
            "pipeline_tag": "fill-mask",
            "architectures": ["BertForMaskedLM"],
            "is_encoder_decoder": False,
        },
        euroeval_version="1.0.0",
        worker_version="1.0",
        image_digest="unattested",
        gpu_memory_utilisation=0.8,
        selected_gpu_index=0,
        selected_gpu_uuid="gpu",
        expected_scope={
            "policy_version": "obsolete",
            "language_group": "Baltic",
            "task_groups": ["classification"],
            "warnings": [],
            "allowed_identity_suffix_sets": [['["sentiment-lv",true,false]']],
        },
        contamination_canary={"status": "required"},
    )
    assert await put_lease(redis=native_redis_client, lease=lease)
    marker = sign_volunteer_marker(
        issue_number=42,
        marker={
            "protocol_version": PROTOCOL_VERSION,
            "coordinator": "coordinator",
            "submission": "active",
            "public_assignees": [],
            "leases": [
                {
                    "lease_id": lease["lease_id"],
                    "language": "lv",
                    "worker": "worker",
                    "contributor": "Alice",
                    "expires_at": lease["expires_at"],
                    "ownership_mode": "public",
                }
            ],
        },
    )
    issue: GithubIssue = {
        "number": 42,
        "title": "[MODEL EVALUATION REQUEST] org/model",
        "body": replace_volunteer_marker(
            body="- [x] Baltic languages (Latvian, Lithuanian)", marker=marker
        ),
        "state": "open",
        "labels": [],
        "assignees": [{"login": "Alice"}],
    }
    uploads: dict[str, bytes] = {}
    canonical: dict[str, object] = {}

    def upload(api: HfApi, bucket_id: str, add: list[tuple[bytes, str]]) -> None:
        """Capture the official SDK's externally observable bucket writes.

        Args:
            api: Official SDK adapter.
            bucket_id: Target private bucket.
            add: Exact bytes and object paths.
        """
        for content, path in add:
            uploads[path] = content

    def provider(request: httpx.Request) -> httpx.Response:
        """Serve current signed ownership and explicitly configured coverage.

        Args:
            request: Injected provider operation.

        Returns:
            Current issue, canonical record or absent staging evidence.
        """
        if request.url.host == "api.github.com" and not request.url.path.startswith(
            "/repos/"
        ):
            return app_grant_provider(request)
        if request.url.path == "/repos/EuroEval/EuroEval/issues/42":
            if request.method == "PATCH":
                issue["body"] = json.loads(request.content)["body"]
            return httpx.Response(200, json=issue)
        if request.url.path == "/api/buckets/runtime/staging":
            return httpx.Response(200, json={"private": True})
        if request.url.path.startswith("/buckets/EuroEval/results/resolve/"):
            record = canonical.get(request.url.path.rsplit("/", 1)[1])
            if callable(record):
                return t.cast(t.Callable[[], httpx.Response], record)()
            if isinstance(record, httpx.Response):
                return record
            if record is not None:
                return httpx.Response(200, json=record)
        return httpx.Response(404)

    monkeypatch.setattr(HfApi, "batch_bucket_files", upload)
    async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as outbound:
        app = create_app(http_client=outbound, evaluated_models={})
        app.state.redis = native_redis_client
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://runtime.test",
            headers={"Authorization": f"Bearer {credential}"},
        ) as client:
            yield RuntimeWorker(client, lease, issue, uploads, canonical)


@pytest.mark.anyio
async def test_canonical_only_plan_does_not_create_empty_submission(
    runtime_worker: RuntimeWorker,
) -> None:
    """Report already-covered work without fabricating staged provenance."""
    worker = runtime_worker
    fields = worker.upload_fields(LATVIAN)
    worker.canonical["sentiment-lv__test__zeroshot.json"] = json.loads(
        t.cast(str, fields["record_json"])
    )
    registered = await worker.post("plan", applicable_identity_suffixes=[LATVIAN])
    assert registered.status_code == 409, registered.text
    assert registered.json()["code"] == "already_covered"
    covered = await worker.post("finalise")
    assert covered.status_code == 409, covered.text
    assert covered.json()["code"] == "already_covered"
    assert not worker.uploads


@pytest.mark.anyio
async def test_finalise_requires_exact_runtime_completeness(
    runtime_worker: RuntimeWorker,
) -> None:
    """A partial uploaded plan cannot become a review manifest."""
    worker = runtime_worker
    registered = await worker.post(
        "plan", applicable_identity_suffixes=[LATVIAN, OTHER]
    )
    assert registered.status_code == 200, registered.text
    uploaded = await worker.post("result", **worker.upload_fields(LATVIAN))
    assert uploaded.status_code == 201, uploaded.text
    incomplete = await worker.post("finalise")
    assert incomplete.status_code == 409, incomplete.text
    assert not any(path.startswith("volunteer/manifests/") for path in worker.uploads)


@pytest.mark.anyio
async def test_invalid_outcomes_are_frozen_without_becoming_coverage(
    runtime_worker: RuntimeWorker,
    native_redis_client: Redis,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep failure claims across upload retries without looking them up as evidence.

    Args:
        runtime_worker: Authenticated public worker and evidence providers.
        native_redis_client: Disposable authoritative progress store.
        monkeypatch: Isolated official staging upload failure.
    """
    worker = runtime_worker
    worker.lease["contamination_canary"] = {"status": "not_required"}
    assert await save_lease(redis=native_redis_client, lease=worker.lease)
    covered_suffix = '["covered-lv",false,false]'
    registered = await worker.post(
        "plan", applicable_identity_suffixes=[LATVIAN, OTHER, covered_suffix]
    )
    assert registered.status_code == 200, registered.text
    uploaded = await worker.post("result", **worker.upload_fields(LATVIAN))
    assert uploaded.status_code == 201, uploaded.text
    worker.canonical["covered-lv__test__zeroshot.json"] = json.loads(
        t.cast(str, worker.upload_fields(covered_suffix)["record_json"])
    )
    worker.canonical["reading-lv__val__none.json"] = httpx.Response(503)
    outcomes = [{"identity_suffix": OTHER, "reason": "No usable labels"}]
    original_upload = HfApi.batch_bucket_files

    def fail_upload(api: HfApi, bucket_id: str, add: list[tuple[bytes, str]]) -> None:
        """Model an unavailable staging write.

        Args:
            api: Official SDK adapter.
            bucket_id: Target private bucket.
            add: Exact bytes and object paths.

        Raises:
            OSError: While the staging provider is unavailable.
        """
        raise OSError("staging unavailable")

    monkeypatch.setattr(HfApi, "batch_bucket_files", fail_upload)
    interrupted = await worker.post("finalise", invalid_benchmarks=outcomes)
    assert interrupted.status_code == 502, interrupted.text
    conflict = await worker.post("finalise", invalid_benchmarks=[])
    assert conflict.status_code == 409, conflict.text
    monkeypatch.setattr(HfApi, "batch_bucket_files", original_upload)
    finished = await worker.post("finalise")
    assert finished.status_code == 200, finished.text
    manifest_path = finished.json()["manifest_path"]
    original_manifest = worker.uploads[manifest_path]
    manifest = json.loads(original_manifest)
    assert manifest["invalid_benchmarks"] == outcomes
    assert manifest["canonical_covered_identity_suffixes"] == [covered_suffix]
    assert set(manifest["matched_identity_suffixes"]) == {
        LATVIAN,
        OTHER,
        covered_suffix,
    }
    assert len(manifest["results"]) == 1
    assert manifest["reused_results"] == []
    assert manifest["automated_checks"]["result_count"] == 1
    for fields, expected in (
        ({}, 200),
        ({"invalid_benchmarks": outcomes}, 200),
        ({"invalid_benchmarks": []}, 409),
        (
            {"invalid_benchmarks": [{"identity_suffix": OTHER, "reason": "Changed"}]},
            409,
        ),
    ):
        retried = await worker.post("finalise", **fields)
        assert retried.status_code == expected, retried.text
        assert worker.uploads[manifest_path] == original_manifest


@pytest.mark.anyio
@pytest.mark.parametrize("upload_result", [False, True])
async def test_invalid_outcomes_do_not_replace_results_or_required_canaries(
    runtime_worker: RuntimeWorker, upload_result: bool
) -> None:
    """Failure claims cannot create failure-only submissions or waive canaries.

    Args:
        runtime_worker: Authenticated public worker with a required canary.
        upload_result: Whether a real ordinary score exists without its canary.
    """
    worker = runtime_worker
    registered = await worker.post(
        "plan", applicable_identity_suffixes=[LATVIAN, OTHER]
    )
    assert registered.status_code == 200, registered.text
    if upload_result:
        uploaded = await worker.post("result", **worker.upload_fields(LATVIAN))
        assert uploaded.status_code == 201, uploaded.text
    outcomes = [
        {"identity_suffix": suffix, "reason": "No score"}
        for suffix in ([OTHER] if upload_result else [LATVIAN, OTHER])
    ]
    rejected = await worker.post("finalise", invalid_benchmarks=outcomes)
    assert rejected.status_code == (422 if upload_result else 409), rejected.text
    assert not any(path.startswith("volunteer/manifests/") for path in worker.uploads)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "outcomes",
    [
        None,
        {},
        [{"identity_suffix": OTHER, "reason": ""}],
        [{"identity_suffix": OTHER, "reason": "x" * 513}],
        [{"identity_suffix": OTHER, "reason": "failed", "score": 0}],
        [{"identity_suffix": '["reading-lv",1,null]', "reason": "failed"}],
        [{"identity_suffix": '["reading-lv", true, null]', "reason": "failed"}],
        [
            {
                "identity_suffix": '["contamination-canary-lv",null,null]',
                "reason": "failed",
            }
        ],
        [
            {
                "identity_suffix": '["contamination-detection",null,null]',
                "reason": "failed",
            }
        ],
        [{"identity_suffix": '["outside",null,null]', "reason": "failed"}],
        [{"identity_suffix": LATVIAN, "reason": "failed"}],
        [
            {"identity_suffix": OTHER, "reason": "failed"},
            {"identity_suffix": OTHER, "reason": "failed again"},
        ],
    ],
)
async def test_invalid_outcomes_reject_malformed_or_conflicting_claims(
    runtime_worker: RuntimeWorker, outcomes: object
) -> None:
    """Reject invalid claims before staging a manifest.

    Args:
        runtime_worker: Authenticated public worker and evidence providers.
        outcomes: Malformed, nonordinary, duplicated or scored failure claims.
    """
    worker = runtime_worker
    registered = await worker.post(
        "plan", applicable_identity_suffixes=[LATVIAN, OTHER]
    )
    assert registered.status_code == 200, registered.text
    uploaded = await worker.post("result", **worker.upload_fields(LATVIAN))
    assert uploaded.status_code == 201, uploaded.text
    rejected = await worker.post("finalise", invalid_benchmarks=outcomes)
    assert rejected.status_code == 422, rejected.text
    assert not any(path.startswith("volunteer/manifests/") for path in worker.uploads)


@pytest.mark.anyio
async def test_legacy_latvian_test_split_upload_requires_and_obeys_runtime_plan(
    runtime_worker: RuntimeWorker,
) -> None:
    """Ignore old validation-only metadata while protecting duplicates and canaries."""
    worker = runtime_worker
    fields = worker.upload_fields(LATVIAN)
    for route, payload in (("result", fields), ("finalise", {})):
        missing = await worker.post(route, **payload)
        assert missing.status_code == 426, missing.text
        assert missing.json()["code"] == "worker_update_required"
    accepted = await worker.post(
        "result", **fields, applicable_identity_suffixes=[LATVIAN]
    )
    assert accepted.status_code == 201, accepted.text
    changed_duplicate = await worker.post(
        "result", **fields, applicable_identity_suffixes=[OTHER]
    )
    assert changed_duplicate.status_code == 409, changed_duplicate.text
    outside = await worker.post("result", **worker.upload_fields(OTHER))
    assert outside.status_code == 422, outside.text
    duplicate = await worker.post("result", **fields)
    assert duplicate.status_code == 200, duplicate.text
    assert duplicate.json()["status"] == "duplicate"
    changed_final = await worker.post("finalise", applicable_identity_suffixes=[OTHER])
    assert changed_final.status_code == 409, changed_final.text
    no_canary = await worker.post("finalise")
    assert no_canary.status_code == 422, no_canary.text
    assert not any(path.startswith("volunteer/manifests/") for path in worker.uploads)


@pytest.mark.anyio
async def test_overlapping_finalisations_preserve_winning_outcomes_and_manifest(
    runtime_worker: RuntimeWorker, native_redis_client: Redis
) -> None:
    """Reject competing initial claims without replacing a completed submission.

    Args:
        runtime_worker: Authenticated public worker and evidence providers.
        native_redis_client: Disposable authoritative receipt store.
    """
    worker = runtime_worker
    worker.lease["contamination_canary"] = {"status": "not_required"}
    assert await save_lease(redis=native_redis_client, lease=worker.lease)
    registered = await worker.post(
        "plan", applicable_identity_suffixes=[LATVIAN, OTHER]
    )
    assert registered.status_code == 200, registered.text
    uploaded = await worker.post("result", **worker.upload_fields(LATVIAN))
    assert uploaded.status_code == 201, uploaded.text
    validating = asyncio.Event()
    resume = asyncio.Event()

    class PausedCoverage(httpx.AsyncByteStream):
        """Delay the first canonical lookup before any receipt has been persisted."""

        async def __aiter__(self) -> t.AsyncIterator[bytes]:
            """Wait for the competing route before completing the evidence response.

            Yields:
                Canonical scored evidence bytes.
            """
            if not validating.is_set():
                validating.set()
                await resume.wait()
            raw = t.cast(str, worker.upload_fields(LATVIAN)["record_json"])
            worker.canonical["sentiment-lv__test__zeroshot.json"] = json.loads(raw)
            yield raw.encode()

    def paused_response() -> httpx.Response:
        """Provide independent canonical reads while delaying only the first.

        Returns:
            Fresh streaming canonical response.
        """
        return httpx.Response(200, stream=PausedCoverage())

    worker.canonical["sentiment-lv__test__zeroshot.json"] = paused_response
    outcomes = [{"identity_suffix": OTHER, "reason": "No usable labels"}]
    competing = [{"identity_suffix": OTHER, "reason": "Different failure"}]
    first = asyncio.create_task(worker.post("finalise", invalid_benchmarks=outcomes))
    try:
        await asyncio.wait_for(validating.wait(), timeout=10)
        assert (
            await native_redis_client.get("euroeval:worker:finalisation:runtime-lease")
            is None
        )
        overlap = await worker.post("finalise", invalid_benchmarks=competing)
    finally:
        resume.set()
        finished = await asyncio.wait_for(first, timeout=10)
    assert finished.status_code == 200, finished.text
    assert overlap.status_code in {409, 503}, overlap.text
    manifest_path = finished.json()["manifest_path"]
    original_manifest = worker.uploads[manifest_path]
    original_receipt = await native_redis_client.get(
        "euroeval:worker:finalisation:runtime-lease"
    )
    assert original_receipt is not None
    assert json.loads(original_receipt)["status"] == "ready"
    assert json.loads(original_receipt)["invalid_benchmarks"] == outcomes
    assert json.loads(original_manifest)["invalid_benchmarks"] == outcomes
    rejected = await worker.post("finalise", invalid_benchmarks=competing)
    assert rejected.status_code == 409, rejected.text
    retried = await worker.post("finalise", invalid_benchmarks=outcomes)
    assert retried.status_code == 200, retried.text
    assert retried.json()["status"] == "already_finalised"
    assert worker.uploads[manifest_path] == original_manifest
    assert (
        await native_redis_client.get("euroeval:worker:finalisation:runtime-lease")
        == original_receipt
    )


@pytest.mark.anyio
async def test_runtime_plan_freezes_set_and_fences_ownership(
    runtime_worker: RuntimeWorker,
) -> None:
    """Accept equivalent reorderings but reject changed or ownerless plans."""
    worker = runtime_worker
    response = await worker.post("plan", applicable_identity_suffixes=[LATVIAN, OTHER])
    assert response.status_code == 200, response.text
    assert response.json()["covered_identity_suffixes"] == []
    reordered = await worker.post("plan", applicable_identity_suffixes=[OTHER, LATVIAN])
    assert reordered.status_code == 200, reordered.text
    for changed in ([LATVIAN], [LATVIAN, OTHER, '["extra",null,null]']):
        refused = await worker.post("plan", applicable_identity_suffixes=changed)
        assert refused.status_code == 409, refused.text
    worker.issue["body"] = "- [x] Baltic languages (Latvian, Lithuanian)"
    lost = await worker.post("plan", applicable_identity_suffixes=[LATVIAN, OTHER])
    assert lost.status_code == 409, lost.text
    assert not worker.uploads


@pytest.mark.anyio
@pytest.mark.parametrize(
    "identities",
    [
        None,
        [],
        [LATVIAN, LATVIAN],
        ['["dataset",1,false]'],
        ['["contamination-canary",null,null]'],
    ],
)
async def test_runtime_plan_rejects_malformed_or_nonordinary_identities(
    runtime_worker: RuntimeWorker, identities: object
) -> None:
    """Do not freeze absent, empty, duplicate, coercible or canary plans."""
    response = await runtime_worker.post(
        "plan", applicable_identity_suffixes=identities
    )
    assert response.status_code == 422, response.text
    absent = await runtime_worker.post("plan")
    assert absent.status_code == 422, absent.text
    valid = await runtime_worker.post("plan", applicable_identity_suffixes=[LATVIAN])
    assert valid.status_code == 200, valid.text


@pytest.mark.anyio
async def test_uploaded_legacy_manifest_can_finish_without_registering_a_plan(
    runtime_worker: RuntimeWorker, native_redis_client: Redis
) -> None:
    """Recover an already-uploaded legacy manifest without rewriting its evidence."""
    worker = runtime_worker
    manifest_path = "volunteer/manifests/runtime-lease.json"
    fields = worker.upload_fields(LATVIAN)
    entry = {
        "digest": fields["digest"],
        "identity": '["org/model","sentiment-lv",false,false]',
        "path": f"volunteer/submissions/runtime-lease/results/{fields['digest']}.json",
        "warnings": [],
    }
    original_manifest = json.dumps(
        {"results": [entry], "expected_scope": worker.lease["expected_scope"]}
    ).encode()
    worker.uploads[manifest_path] = original_manifest
    await native_redis_client.set(
        name="euroeval:worker:finalisation:runtime-lease",
        value=json.dumps(
            {
                "status": "manifest_uploaded",
                "submission_id": "runtime-lease",
                "lease": worker.lease,
                "entries": [entry],
                "manifest_path": manifest_path,
            }
        ),
    )
    finished = await worker.post("finalise")
    assert finished.status_code == 200, finished.text
    retry = await worker.post("finalise")
    assert retry.status_code == 200, retry.text
    assert retry.json()["status"] == "already_finalised"
    assert worker.uploads == {manifest_path: original_manifest}
