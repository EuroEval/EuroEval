"""Worker upload, finalisation and reviewer transitions through public HTTP."""

from __future__ import annotations

import asyncio
import hashlib
import json
import typing as t
from urllib.parse import unquote

import httpx
import pytest
from conftest import AppGrantProvider
from huggingface_hub import HfApi
from redis.asyncio import Redis

from euroeval_api.app import create_app
from euroeval_api.canary import (
    CANARY_CORPUS_ID,
    CANARY_CORPUS_REVISION,
    CANARY_CORPUS_SHA256,
    CANARY_EVIDENCE_SCHEMA,
    CANARY_GENERATION_VERSION,
    CANARY_NORMALISER_VERSION,
    CANARY_PROTOCOL_VERSION,
)
from euroeval_api.dependencies import PROTOCOL_VERSION
from euroeval_api.github import GithubIssue
from euroeval_api.leases import Lease
from euroeval_api.markers import (
    parse_volunteer_marker,
    replace_volunteer_marker,
    sign_volunteer_marker,
    verify_volunteer_marker,
)
from euroeval_api.state import record_worker_decline


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("outcome", "managed", "repair_stalls"),
    [("accepted", False, False), ("rejected", True, False), ("accepted", False, True)],
)
async def test_upload_finalise_and_review(
    monkeypatch: pytest.MonkeyPatch,
    native_redis_client: Redis,
    valid_app_configuration: None,
    app_grant_provider: AppGrantProvider,
    outcome: str,
    managed: bool,
    repair_stalls: bool,
) -> None:
    """Preserve exact uploaded bytes, idempotent receipts and immutable decisions.

    Args:
        monkeypatch:
            Isolated provider credentials and official upload adapter.
        native_redis_client:
            Native client connected to disposable Redis.
        valid_app_configuration:
            Complete synthetic GitHub App settings for issued credentials.
        app_grant_provider:
            Synthetic installation and retained user-authority provider.
        outcome:
            Reviewer terminal decision.
        managed:
            Whether the worker uses launcher-managed image validation.
        repair_stalls:
            Whether the initial assignment exceeds the claim response deadline.
    """
    for name, value in {
        "GITHUB_TOKEN": "test-github",
        "VOLUNTEER_MARKER_SECRET": "test-marker",
        "HF_STAGING_BUCKET": "test/private-staging",
        "HF_TOKEN": "test-hf",
        "VOLUNTEER_PROMOTION_SECRET": "test-reviewer",
    }.items():
        monkeypatch.setenv(name, value)
    lease = t.cast(
        Lease,
        {
            "lease_id": "workflow-lease",
            "issue_number": 42,
            "language": "el",
            "worker": "worker",
            "contributor": "Alice",
            "ownership_mode": "public",
            "expires_at": "2099-01-01T00:00:00Z",
            "model_id": "org/model",
            "model_revision": "a" * 40,
            "model_type": "encoder",
            "model_metadata": {},
            "euroeval_version": "18.4.0.dev0",
            "worker_version": "1.0",
            "image_digest": "sha256:" + "a" * 64,
            "gpu_memory_utilisation": 0.9,
            "selected_gpu_index": 0,
            "selected_gpu_uuid": "gpu-0",
            "record_revision_required": True,
            "expected_scope": {
                "policy_version": "fixture",
                "language_group": "Greek",
                "task_groups": ["classification"],
                "warnings": [],
                "allowed_identity_suffix_sets": [['["norec",false,false]']],
            },
        },
    )
    monkeypatch.setenv("VOLUNTEER_WORKER_IMAGE_DIGEST", lease["image_digest"])
    monkeypatch.setenv("VOLUNTEER_WORKER_VERSION", "2.0")
    monkeypatch.setenv("EUROEVAL_VERSION", "18.6.0.dev0")
    credential = "test-worker-credential"
    await app_grant_provider.retain(
        redis=native_redis_client, credential=credential, contributor="Alice"
    )
    marker = sign_volunteer_marker(
        issue_number=42,
        marker={
            "protocol_version": PROTOCOL_VERSION,
            "coordinator": "coordinator",
            "submission": "active",
            "public_assignees": [],
            "leases": [],
        },
    )
    issue: GithubIssue = {
        "number": 42,
        "title": "[MODEL EVALUATION REQUEST] org/model",
        "body": replace_volunteer_marker(body="- [X] Greek\n", marker=marker),
        "state": "open",
        "labels": [],
        "assignees": [],
    }
    uploads: dict[str, bytes] = {}

    def upload(api: HfApi, bucket_id: str, add: list[tuple[bytes, str]]) -> None:
        """Model the official SDK's batch upload into the private bucket.

        Args:
            api:
                Official SDK instance receiving the upload.
            bucket_id:
                Target bucket.
            add:
                Exact bytes and object paths.
        """
        assert bucket_id == "test/private-staging"
        for content, path in add:
            uploads[path] = content

    async def provider(request: httpx.Request) -> httpx.Response:
        """Apply GitHub mutations and expose private-bucket metadata.

        Args:
            request:
                Outbound provider operation.

        Returns:
            Contract-specific provider response.
        """
        nonlocal repair_stalls
        path = request.url.path
        payload = json.loads(request.content) if request.content else {}
        if request.url.host == "huggingface.co":
            if path.startswith("/buckets/EuroEval/results/resolve/"):
                return httpx.Response(404)
            if path.startswith("/api/buckets/") and "/tree/" in path:
                prefix = request.url.params.get("prefix", "")
                entries = [
                    {"type": "file", "path": object_path}
                    for object_path in uploads
                    if object_path.startswith(prefix)
                ]
                return httpx.Response(200, json=entries)
            if "/resolve/" in path:
                object_path = unquote(path.split("/resolve/", 1)[1])
                content = uploads.get(object_path)
                return (
                    httpx.Response(200, content=content)
                    if content is not None
                    else httpx.Response(404)
                )
            if path.startswith("/api/buckets/"):
                return httpx.Response(200, json={"private": True})
            if path == "/api/models/org/model":
                return httpx.Response(
                    200,
                    json={
                        "id": "org/model",
                        "sha": "a" * 40,
                        "private": False,
                        "gated": False,
                        "pipeline_tag": "fill-mask",
                        "siblings": [
                            {"rfilename": "config.json", "size": 100},
                            {"rfilename": "model.safetensors", "size": 1000000},
                        ],
                    },
                )
            if path.endswith("/config.json"):
                return httpx.Response(
                    200,
                    json={
                        "model_type": "bert",
                        "architectures": ["BertForMaskedLM"],
                        "num_hidden_layers": 2,
                        "hidden_size": 16,
                        "num_attention_heads": 2,
                    },
                )
        if path == "/repos/EuroEval/EuroEval/issues":
            assert request.method == "GET"
            return httpx.Response(200, json=[issue])
        if path.endswith("/assignees") and request.method == "POST":
            if repair_stalls:
                repair_stalls = False
                await asyncio.sleep(24)
            issue["assignees"] = [{"login": login} for login in payload["assignees"]]
            return httpx.Response(200, json=issue)
        if path == "/repos/EuroEval/EuroEval/issues/42":
            if request.method == "PATCH":
                issue["body"] = payload["body"]
            else:
                assert request.method == "GET"
            return httpx.Response(200, json=issue)
        if path.endswith("/assignees") and request.method == "DELETE":
            issue["assignees"] = [
                item
                for item in issue.get("assignees", [])
                if item["login"] not in payload["assignees"]
            ]
            return httpx.Response(200, json=issue)
        if path.endswith("/labels") and request.method == "POST":
            issue["labels"] = [
                *issue.get("labels", []),
                *({"name": label} for label in payload["labels"]),
            ]
            return httpx.Response(200, json=issue["labels"])
        if "/labels/" in path and request.method == "DELETE":
            name = path.rsplit("/", 1)[1]
            issue["labels"] = [
                item for item in issue.get("labels", []) if item["name"] != name
            ]
            return httpx.Response(204)
        return app_grant_provider(request)

    monkeypatch.setattr(HfApi, "batch_bucket_files", upload)
    record_json = json.dumps(
        {
            "schema_version": "0.3.0",
            "model_info": {"id": "org/model", "revision": "main"},
            "eval_library": {
                "name": "euroeval",
                "version": "18.4.0.dev0",
                "additional_details": {
                    "dataset": "norec",
                    "task": "sentiment-classification",
                    "languages": ["el"],
                    "raw_results": [{"failed_instances": []}],
                    "validation_split": False,
                    "few_shot": False,
                },
            },
            "evaluation_results": [
                {
                    "evaluation_name": "accuracy",
                    "score_details": {"score": 0.8},
                    "source_data": {"dataset_name": "norec"},
                    "metric_config": {"lower_is_better": False},
                }
            ],
        },
        ensure_ascii=False,
        indent=2,
    )
    digest = hashlib.sha256(record_json.encode()).hexdigest()
    payload = {
        name: lease[name]
        for name in (
            "lease_id",
            "issue_number",
            "language",
            "model_id",
            "model_revision",
            "euroeval_version",
            "image_digest",
            "worker_version",
        )
    }
    payload.update(
        protocol_version=PROTOCOL_VERSION, record_json=record_json, digest=digest
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as outbound:
        app = create_app(http_client=outbound, evaluated_models={})
        app.state.redis = native_redis_client
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            worker = {"Authorization": f"Bearer {credential}"}
            claim_request = {
                "protocol_version": PROTOCOL_VERSION,
                "worker_version": "1.0",
                "euroeval_version": "18.6.0.dev0",
                "image_digest": "sha256:" + "b" * 64,
                "language": "el",
                "capabilities": ["runtime_plan_v1"]
                + (["managed_image_v1"] if managed else []),
                "hardware": {
                    "architecture": "amd64",
                    "free_disk_bytes": 10**12,
                    "gpu_memory_utilisation": 0.9,
                    "selected_gpu_index": 0,
                    "selected_gpu_uuid": "gpu-0",
                    "gpus": [
                        {
                            "index": 0,
                            "uuid": "gpu-0",
                            "name": "Test GPU",
                            "free_memory_bytes": 10**11,
                            "total_memory_bytes": 10**11,
                        }
                    ],
                },
            }
            original_body = issue["body"]
            if managed:
                refused_image = await client.post(
                    "/api/worker/claim",
                    headers=worker,
                    json={**claim_request, "image_digest": {"invalid": "digest"}},
                )
                assert refused_image.status_code == 400, refused_image.text
                assert issue["body"] == original_body
            else:
                await native_redis_client.execute_command(
                    *["ACL", "SETUSER", "default", "-exists"]
                )
                try:
                    unavailable = await client.post(
                        "/api/worker/claim", headers=worker, json=claim_request
                    )
                    assert unavailable.status_code == 503, unavailable.text
                    assert issue["body"] == original_body
                finally:
                    await native_redis_client.execute_command(
                        *["ACL", "SETUSER", "default", "+exists"]
                    )
                await record_worker_decline(
                    redis=native_redis_client,
                    worker=hashlib.sha256(credential.encode()).hexdigest()[:24],
                    model_id="Org/Model",
                    revision="main",
                    reason="evaluation_failed",
                )
                declined = await client.post(
                    "/api/worker/claim", headers=worker, json=claim_request
                )
                assert declined.status_code == 200, declined.text
                assert declined.json().get("status") == "no_work"
                assert issue["body"] == original_body
                alternate = "another-worker-credential"
                await app_grant_provider.retain(
                    redis=native_redis_client, credential=alternate, contributor="Alice"
                )
                worker = {"Authorization": f"Bearer {alternate}"}
            expected_image = claim_request["image_digest"] if managed else "unattested"
            claimed = await client.post(
                "/api/worker/claim", headers=worker, json=claim_request
            )
            assert claimed.status_code == 200, claimed.text
            assert "lease_id" in claimed.json(), claimed.text
            lease = t.cast(Lease, claimed.json())
            assert lease["image_digest"] == expected_image
            payload.update(
                {
                    name: lease[name]
                    for name in (
                        "lease_id",
                        "issue_number",
                        "language",
                        "model_id",
                        "model_revision",
                        "euroeval_version",
                        "image_digest",
                        "worker_version",
                    )
                }
            )
            registered = await client.post(
                "/api/worker/plan",
                json={
                    "protocol_version": PROTOCOL_VERSION,
                    "lease_id": lease["lease_id"],
                    "applicable_identity_suffixes": ['["norec",false,false]'],
                },
                headers=worker,
            )
            assert registered.status_code == 200, registered.text
            heartbeat = await client.post(
                "/api/worker/heartbeat",
                json={
                    "protocol_version": PROTOCOL_VERSION,
                    "lease_id": lease["lease_id"],
                },
                headers=worker,
            )
            assert heartbeat.status_code == 200, heartbeat.text
            owned_body = issue["body"]
            forged = parse_volunteer_marker(body=owned_body)
            assert forged is not None
            forged["coordinator"] = "forged-coordinator"
            issue["body"] = replace_volunteer_marker(
                body=owned_body or "", marker=forged
            )
            refused = await client.post(
                "/api/worker/result", json=payload, headers=worker
            )
            assert refused.status_code == 409
            assert not uploads
            issue["body"] = owned_body
            response = await client.post(
                "/api/worker/result", json=payload, headers=worker
            )
            assert response.status_code == 201, response.text
            receipt = response.json()
            assert uploads[receipt["path"]] == record_json.encode()
            for kind in ("results", "reservations"):
                key = f"euroeval:worker:{kind}:{lease['lease_id']}"
                assert (
                    29 * 86400 < await native_redis_client.ttl(name=key) <= 30 * 86400
                )
            duplicate = await client.post(
                "/api/worker/result", json=payload, headers=worker
            )
            assert duplicate.status_code == 200, duplicate.text
            assert duplicate.json()["status"] == "duplicate"
            assert record_json.encode() in uploads.values()
            changed = {
                **payload,
                "digest": hashlib.sha256((record_json + " ").encode()).hexdigest(),
                "record_json": record_json + " ",
            }
            conflict = await client.post(
                "/api/worker/result", json=changed, headers=worker
            )
            assert conflict.status_code == 409
            canary_record = json.loads(record_json)
            canary_record["eval_library"]["additional_details"].update(
                dataset="contamination-canary",
                task="contamination-detection",
                validation_split=None,
                few_shot=None,
                contamination_canary_evidence=json.dumps(
                    {
                        "schema_version": CANARY_EVIDENCE_SCHEMA,
                        "protocol_version": CANARY_PROTOCOL_VERSION,
                        "normaliser_version": CANARY_NORMALISER_VERSION,
                        "generation_version": CANARY_GENERATION_VERSION,
                        "model_id": "org/model",
                        "requested_revision": "main",
                        "resolved_revision": "main",
                        "identity_kind": "mutable",
                        "backend": "transformers",
                        "corpus_id": CANARY_CORPUS_ID,
                        "corpus_revision": CANARY_CORPUS_REVISION,
                        "corpus_sha256": CANARY_CORPUS_SHA256,
                        "row_count": 256,
                        "status": "not_applicable",
                        "reason": "encoder",
                        "observations": [],
                    }
                ),
            )
            canary_record["evaluation_results"][0]["source_data"]["dataset_name"] = (
                "contamination-canary"
            )
            canary_json = json.dumps(canary_record)
            canary_digest = hashlib.sha256(canary_json.encode()).hexdigest()
            canary_upload = await client.post(
                "/api/worker/result",
                json={**payload, "record_json": canary_json, "digest": canary_digest},
                headers=worker,
            )
            assert canary_upload.status_code == 201, canary_upload.text
            final = await client.post(
                "/api/worker/finalise",
                json={
                    "protocol_version": PROTOCOL_VERSION,
                    "lease_id": lease["lease_id"],
                },
                headers=worker,
            )
            assert final.status_code == 200, final.text
            manifest = json.loads(uploads[final.json()["manifest_path"]])
            assert manifest["applicable_identity_suffixes"] == ['["norec",false,false]']
            assert "expected_scope" not in manifest
            assert "task_groups" not in manifest
            assert manifest["image_digest"] == expected_image
            assert manifest["image_digest_provenance"] == (
                "reported-not-runtime-attested" if managed else "unattested"
            )
            assert {item["digest"] for item in manifest["results"]} == {
                digest,
                canary_digest,
            }
            assert manifest["automated_checks"]["identities_unique"] is True
            assert final.json()["manifest_path"] in uploads
            assert record_json.encode() in uploads.values()
            assert canary_json.encode() in uploads.values()
            assert (
                sum(1 for value in uploads.values() if json.loads(value).get("results"))
                == 1
            )
            retry = await client.post(
                "/api/worker/finalise",
                json={
                    "protocol_version": PROTOCOL_VERSION,
                    "lease_id": lease["lease_id"],
                },
                headers=worker,
            )
            assert retry.status_code == 200, retry.text
            assert retry.json()["status"] == "already_finalised"
            assert final.json()["manifest_path"] in uploads
            review = {"Authorization": "Bearer test-reviewer"}
            records = [
                {
                    "identity": receipt["identity"],
                    "digest": digest,
                    "canonical_path": "org_model/norec__test__zeroshot.json",
                }
            ]
            records.append(
                {
                    "identity": canary_upload.json()["identity"],
                    "digest": canary_digest,
                    "canonical_path": "org_model/contamination-canary__none__none.json",
                }
            )
            decision = {
                "protocol_version": PROTOCOL_VERSION,
                "issue_number": 42,
                "submission_id": lease["lease_id"],
                "outcome": outcome,
                "records": records,
                "reviewer": "Reviewer",
                "publication_owner": "owner-" + "x" * 24,
                "publication_bucket": "EuroEval/results",
            }
            reserved = await client.post(
                "/api/worker/promotion-reserve", json=decision, headers=review
            )
            assert reserved.status_code == 201, reserved.text
            decision.update(
                reservation_token=reserved.json()["token"], decision_digest="b" * 64
            )
            bound = await client.post(
                "/api/worker/promotion-lock", json=decision, headers=review
            )
            assert bound.status_code == 200, bound.text
            observed = await client.post(
                "/api/worker/promotion-status", json=decision, headers=review
            )
            assert observed.status_code == 200, observed.text
            assert observed.json()["status"] == "reserved"
            assert "token" not in observed.json()
            wrong = await client.post(
                "/api/worker/promote",
                json={**decision, "decision_digest": "c" * 64},
                headers=review,
            )
            assert wrong.status_code == 409
            promoted = await client.post(
                "/api/worker/promote", json=decision, headers=review
            )
            assert promoted.status_code == 200, promoted.text
            assert promoted.json()["status"] == outcome
            terminal = await client.post(
                "/api/worker/promotion-status", json=decision, headers=review
            )
            assert terminal.status_code == 200, terminal.text
            assert terminal.json()["status"] == "terminal"
            repeated = await client.post(
                "/api/worker/promote", json=decision, headers=review
            )
            assert repeated.status_code == 200, repeated.text
            reclaimed = await client.post(
                "/api/worker/claim",
                headers={**worker, "content-type": "application/json"},
                content=claimed.request.content,
            )
            assert reclaimed.status_code == 200, reclaimed.text
            if outcome == "accepted":
                assert reclaimed.json()["status"] == "no_work"
            else:
                assert reclaimed.json()["lease_id"] != lease["lease_id"]
                next_payload = {
                    **payload,
                    "lease_id": reclaimed.json()["lease_id"],
                    "applicable_identity_suffixes": ['["norec",false,false]'],
                }
                uploaded_again = await client.post(
                    "/api/worker/result", headers=worker, json=next_payload
                )
                assert uploaded_again.status_code == 201, uploaded_again.text
                canary_again = await client.post(
                    "/api/worker/result",
                    headers=worker,
                    json={
                        **next_payload,
                        "record_json": canary_json,
                        "digest": canary_digest,
                    },
                )
                assert canary_again.status_code == 201, canary_again.text
    observed_marker = parse_volunteer_marker(body=issue["body"])
    assert observed_marker is not None
    assert verify_volunteer_marker(issue_number=42, marker=observed_marker)
    assert observed_marker["submissions"][0]["status"] == outcome
    assert all(path.startswith("volunteer/") for path in uploads)
