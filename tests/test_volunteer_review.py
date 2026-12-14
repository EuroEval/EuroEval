"""Tests for durable volunteer-result review and promotion."""

from __future__ import annotations

import concurrent.futures
import dataclasses
import email.message
import hashlib
import json
import threading
import typing as t
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

from euroeval.canary_evidence import status_evidence
from euroeval_worker import review
from euroeval_worker.review import (
    BrokerReservationResult,
    BrokerStatus,
    BucketApi,
    BucketStore,
    ReviewError,
    VolunteerReviewer,
    inspect_with_broker,
    renew_with_broker,
)
from leaderboards.canonical_publication import BucketApi as CanonicalBucketApi
from leaderboards.canonical_publication import CanonicalPublisher
from leaderboards.eee_validation import validate_eee_record

STAGING = "EuroEval/private-volunteer-staging"
RESULTS = "EuroEval/results"
SUBMISSION = "submission-one"


def test_acceptance_renews_before_each_upload() -> None:
    """Long uploads renew the accepted reservation before every write."""
    renewals: list[list[dict[str, str]]] = []
    renewal_digests: list[str] = []
    api, reviewer, _ = _reviewer(
        record_count=2,
        reserver=lambda issue, submission, outcome, reviewer, records, digest: (
            BrokerReservationResult(
                token="reservation",
                decision_reviewer="maintainer",
                decision_created_at="2026-09-06T12:00:00Z",
            )
        ),
        renewer=lambda issue, submission, outcome, token, records, digest: (
            renewals.append(records) or renewal_digests.append(digest) or token
        ),
    )

    reviewer.decide(SUBMISSION, "accepted", "maintainer")

    assert len(renewals) == 3
    assert len(set(renewal_digests)) == 1
    assert renewal_digests[0] == hashlib.sha256(_decision_content(api)).hexdigest()
    assert all(record["canonical_path"] for record in renewals[0])


class FakeHfApi:
    """In-memory subset of the HfApi bucket interface."""

    def __init__(self) -> None:
        """Initialise empty bucket contents and failure controls."""
        self.files: dict[tuple[str, str], bytes] = {}
        self.uploads: list[tuple[str, str]] = []
        self.uploaded_content: list[tuple[str, str, bytes]] = []
        self.fail_result_upload_number: int | None = None
        self.fail_decision_upload = False
        self.fail_predecessor_upload = False
        self.result_uploads = 0
        self.downloads: list[tuple[str, str]] = []
        self.download_batches: list[list[tuple[str, str]]] = []
        self.tree_prefixes: list[str] = []
        self.decision_upload_barrier: threading.Barrier | None = None

    def batch_bucket_files(
        self, bucket_id: str, add: list[tuple[bytes | Path, str]], token: str
    ) -> None:
        """Store exact object bytes, optionally injecting a partial failure.

        Args:
            bucket_id:
                Bucket id supplied to the test.
            add:
                Add supplied to the test.
            token:
                Token supplied to the test.

        Raises:
            RuntimeError:
                When the configured interruption point is reached.
        """
        for uploaded, path in add:
            content = uploaded.read_bytes() if isinstance(uploaded, Path) else uploaded
            if (
                bucket_id == STAGING
                and path.startswith("volunteer/predecessors/")
                and self.fail_predecessor_upload
            ):
                raise RuntimeError("injected archive interruption")
            if (
                bucket_id == STAGING
                and path.startswith(f"volunteer/decisions/{SUBMISSION}/")
                and self.fail_decision_upload
            ):
                raise RuntimeError("injected decision interruption")
            if bucket_id == RESULTS:
                self.result_uploads += 1
                if self.result_uploads == self.fail_result_upload_number:
                    raise RuntimeError("injected upload interruption")
            if (
                bucket_id == STAGING
                and path.startswith(f"volunteer/decisions/{SUBMISSION}/")
                and self.decision_upload_barrier
            ):
                self.decision_upload_barrier.wait()
            self.files[(bucket_id, path)] = content
            self.uploads.append((bucket_id, path))
            self.uploaded_content.append((bucket_id, path, content))

    def bucket_info(self, bucket: str, token: str) -> SimpleNamespace:
        """Return private metadata.

        Args:
            bucket:
                Bucket identifier for the metadata request.
            token:
                Authentication token for the request.

        Returns:
            Bucket metadata indicating that the bucket is private.
        """
        return SimpleNamespace(private=True)

    def download_bucket_files(
        self,
        bucket_id: str,
        files: list[tuple[str, Path]],
        raise_on_missing_files: bool,
        token: str,
    ) -> None:
        """Write requested objects to local paths.

        Args:
            bucket_id:
                Bucket supplied to the test.
            files:
                Files supplied to the test.
            raise_on_missing_files:
                Raise on missing files supplied to the test.
            token:
                Token supplied to the test.

        Raises:
            FileNotFoundError:
                If a requested object is absent.
        """
        self.download_batches.append([(bucket_id, remote) for remote, _ in files])
        for remote, local in files:
            self.downloads.append((bucket_id, remote))
            content = self.files.get((bucket_id, remote))
            if content is None:
                if raise_on_missing_files:
                    raise FileNotFoundError(remote)
                continue
            local.write_bytes(content)

    def get_bucket_paths_info(
        self, bucket: str, paths: list[str], token: str
    ) -> list[SimpleNamespace]:
        """Return metadata for existing paths.

        Args:
            bucket:
                Bucket identifier containing the requested objects.
            paths:
                Object paths to look up.
            token:
                Authentication token for the request.

        Returns:
            Metadata entries for requested paths present in the fake bucket.
        """
        return [
            self._entry(path, self.files[(bucket, path)])
            for path in paths
            if (bucket, path) in self.files
        ]

    @staticmethod
    def _entry(path: str, content: bytes) -> SimpleNamespace:
        """Entry for this test.

        Args:
            path:
                Path supplied to the test.
            content:
                Content supplied to the test.

        Returns:
            The value returned by the test helper.
        """
        return SimpleNamespace(
            type="file",
            path=path,
            size=len(content),
            xet_hash=hashlib.sha256(content).hexdigest(),
        )

    def list_bucket_tree(
        self, bucket: str, prefix: str, recursive: bool, token: str
    ) -> list[SimpleNamespace]:
        """List matching objects.

        Args:
            bucket:
                Bucket supplied to the test.
            prefix:
                Prefix supplied to the test.
            recursive:
                Recursive supplied to the test.
            token:
                Token supplied to the test.

        Returns:
            Matching in-memory file metadata.
        """
        self.tree_prefixes.append(prefix)
        return [
            self._entry(path, content)
            for (stored_bucket, path), content in self.files.items()
            if stored_bucket == bucket
            and path.startswith(prefix)
            and (recursive or "/" not in path.removeprefix(f"{prefix}/"))
        ]


def _decision_content(api: FakeHfApi) -> bytes:
    """Decision content for this test.

    Args:
        api:
            Api supplied to the test.

    Returns:
        The value returned by the test helper.
    """
    paths = _decision_paths(api)
    assert len(paths) == 1
    return api.files[(STAGING, paths[0])]


def _decision_paths(api: FakeHfApi) -> list[str]:
    """Decision paths for this test.

    Args:
        api:
            Api supplied to the test.

    Returns:
        The value returned by the test helper.
    """
    return sorted(
        path
        for bucket, path in api.files
        if bucket == STAGING and path.startswith(f"volunteer/decisions/{SUBMISSION}/")
    )


def _reviewer(
    record_count: int = 1,
    failed_instances: int = 0,
    reserver: (
        t.Callable[
            [int, str, str, str, list[dict[str, str]], str | None],
            BrokerReservationResult,
        ]
        | None
    ) = None,
    renewer: t.Callable[[int, str, str, str, list[dict[str, str]], str], str]
    | None = None,
    binder: t.Callable[[int, str, str, str, str, list[dict[str, str]]], str]
    | None = None,
) -> tuple[FakeHfApi, VolunteerReviewer, list[tuple[int, str, str]]]:
    """Reviewer for this test.

    Args:
        record_count (optional):
            Record count supplied to the test. Defaults to 1.
        failed_instances (optional):
            Failed samples per record supplied to the test. Defaults to 0.
        reserver (optional):
            Reserver supplied to the test. Defaults to None.
        renewer (optional):
            Renewer supplied to the test. Defaults to None.
        binder (optional):
            Binder supplied to the test. Defaults to None.

    Returns:
        The value returned by the test helper.
    """
    api = FakeHfApi()
    records = [_record(dataset=f"dataset-{index}") for index in range(record_count)]
    for record in records:
        library = t.cast(dict[str, object], record["eval_library"])
        details = t.cast(dict[str, object], library["additional_details"])
        details["raw_results"] = json.dumps(
            [{"failed_instances": [{} for _ in range(failed_instances)]}]
        )
        details["num_failed_instances"] = failed_instances
        evaluation = t.cast(list[dict[str, object]], record["evaluation_results"])[0]
        score_details = t.cast(dict[str, object], evaluation["score_details"])
        score_details["details"] = {"num_failed_instances": str(failed_instances)}
    entries: list[dict[str, object]] = []
    suffixes: list[str] = []
    for index, record in enumerate(records):
        content = json.dumps(record, ensure_ascii=False).encode("utf-8")
        digest = hashlib.sha256(content).hexdigest()
        path = f"volunteer/submissions/{SUBMISSION}/results/{digest}.json"
        api.files[(STAGING, path)] = content
        identity = ["org/model", f"dataset-{index}", False, False]
        entries.append(
            {
                "digest": digest,
                "identity": json.dumps(identity, separators=(",", ":")),
                "path": path,
                "warnings": [],
            }
        )
        suffixes.append(json.dumps(identity[1:], separators=(",", ":")))
    manifest: dict[str, object] = {
        "protocol_version": "volunteer-worker/v1",
        "submission_id": SUBMISSION,
        "issue_number": 12,
        "verified_contributor": "alice",
        "model": {"id": "org/model", "revision": "d" * 40},
        "language": "da",
        "language_group": (
            "Scandinavian languages (Danish, Faroese, Icelandic, Norwegian, Swedish)"
        ),
        "euroeval_version": "18.1.0.dev0",
        "model_type": "generative",
        "worker_version": "1.0.0",
        "image_digest": "sha256:image",
        "created_at": "2026-09-06T10:00:00Z",
        "expected_scope": {
            "policy_version": "volunteer-scope/18.1.0.dev0",
            "language_group": (
                "Scandinavian languages "
                "(Danish, Faroese, Icelandic, Norwegian, Swedish)"
            ),
            "allowed_identity_suffix_sets": [suffixes],
            "task_groups": [
                "multiple_choice_classification",
                "question_answering",
                "sequence_classification",
                "text_to_text",
                "token_classification",
            ],
            "warnings": [],
        },
        "results": entries,
        "automated_checks": {
            "result_count": record_count,
            "identities_unique": True,
            "failed_instances": record_count * failed_instances,
            "warnings": [],
        },
    }
    _store_manifest(api, manifest)
    calls: list[tuple[int, str, str]] = []
    store = BucketStore(
        api=t.cast(BucketApi, api), token="token", staging_bucket=STAGING
    )
    reviewer = VolunteerReviewer(
        store=store,
        results_bucket=RESULTS,
        promoter=lambda issue, submission, outcome: calls.append(
            (issue, submission, outcome)
        ),
        reserver=reserver,
        renewer=renewer,
        binder=binder,
        publisher=CanonicalPublisher(
            api=t.cast(CanonicalBucketApi, api), token="token", bucket=RESULTS
        ),
    )
    return api, reviewer, calls


def _record(dataset: str) -> dict[str, object]:
    """Record for this test.

    Args:
        dataset:
            Dataset supplied to the test.

    Returns:
        The value returned by the test helper.
    """
    return {
        "schema_version": "0.3.0",
        "model_info": {
            "id": "org/model",
            "revision": "d" * 40,
            "additional_details": {
                "commercially_licensed": True,
                "open": True,
                "trained_from_scratch": False,
            },
        },
        "eval_library": {
            "name": "euroeval",
            "version": "18.1.0.dev4",
            "additional_details": {
                "dataset": dataset,
                "task": "classification",
                "language": "da",
                "languages": '["da"]',
                "raw_results": "[]",
                "few_shot": False,
                "validation_split": False,
                "num_failed_instances": 0,
            },
        },
        "eval_timestamp": 20,
        "evaluation_results": [
            {
                "evaluation_name": "accuracy",
                "source_data": {"dataset_name": dataset},
                "metric_config": {
                    "lower_is_better": False,
                    "min_score": 0,
                    "max_score": 100,
                },
                "score_details": {"score": 80},
            }
        ],
    }


def _store_manifest(api: FakeHfApi, manifest: dict[str, object]) -> None:
    """Store manifest for this test.

    Args:
        api:
            Api supplied to the test.
        manifest:
            Manifest supplied to the test.
    """
    api.files[(STAGING, f"volunteer/manifests/{SUBMISSION}.json")] = json.dumps(
        manifest
    ).encode("utf-8")


def test_accepted_history_ignores_later_canonical_results() -> None:
    """Advancing canonical results does not make an accepted submission pending."""
    api, reviewer, _ = _reviewer()
    reviewer.decide(submission_id=SUBMISSION, outcome="accepted", reviewer="maintainer")
    record = reviewer.show(submission_id=SUBMISSION).records[0]
    successor = json.loads(record.content)
    successor["eval_library"]["version"] = "19.0.0"
    successor["eval_timestamp"] += 1
    successor["evaluation_results"][0]["score_details"]["score"] += 1
    api.files[(RESULTS, record.canonical_path)] = json.dumps(successor).encode()
    assert reviewer.list_pending_submissions() == []
    assert len(reviewer.list_submissions()) == 1
    assert reviewer.show(submission_id=SUBMISSION).canonical_observations[0].conflict


@pytest.mark.parametrize("status", ["absent", "reserved"])
def test_active_partial_decision_stays_pending_and_resumes_original_plan(
    status: BrokerStatus,
) -> None:
    """Read-only active status cannot complete or alter a partial replacement.

    Args:
        status: Broker status for a decision with interrupted publication.
    """
    api, reviewer, calls = _reviewer(record_count=2)
    _seed_older_results(api=api, reviewer=reviewer)
    inspected = reviewer.show(submission_id=SUBMISSION)
    api.fail_result_upload_number = 2
    with pytest.raises(RuntimeError, match="interruption"):
        reviewer.decide(
            submission_id=SUBMISSION,
            outcome="accepted",
            reviewer="alice",
            plan_fingerprint=inspected.plan_fingerprint,
        )
    decision = _decision_content(api)
    reviewer.status_checker = lambda issue, submission, outcome, records, digest: status
    uploads = list(api.uploads)
    assert [summary[0] for summary in reviewer.list_pending_submissions()] == [
        SUBMISSION
    ]
    assert api.uploads == uploads
    assert calls == []
    api.fail_result_upload_number = None
    reviewer.decide(
        submission_id=SUBMISSION,
        outcome="accepted",
        reviewer="bob",
        plan_fingerprint=inspected.plan_fingerprint,
    )
    assert _decision_content(api) == decision
    assert reviewer.list_pending_submissions() == []
    assert calls == [(12, SUBMISSION, "accepted")]


def _seed_older_results(
    api: FakeHfApi, reviewer: VolunteerReviewer
) -> dict[str, bytes]:
    """Populate older canonical results for replacement tests.

    Args:
        api:
            In-memory bucket adapter.
        reviewer:
            Public reviewer used to inspect staged records.

    Returns:
        Exact predecessor bytes indexed by canonical path.
    """
    predecessors: dict[str, bytes] = {}
    for record in reviewer.show(submission_id=SUBMISSION).records:
        predecessor = json.loads(record.content)
        predecessor["eval_library"]["version"] = "17.0.0"
        predecessor["eval_timestamp"] = 10
        predecessor["evaluation_results"][0]["score_details"]["score"] = 79
        content = json.dumps(predecessor).encode()
        api.files[(RESULTS, record.canonical_path)] = content
        predecessors[record.canonical_path] = content
    return predecessors


def test_ambiguous_result_conflict_requires_explicit_review() -> None:
    """Ambiguous canonical changes cannot be auto-approved or published."""
    api, reviewer, broker_calls = _reviewer()
    report = reviewer.show(submission_id=SUBMISSION)
    staged = report.records[0]
    existing = json.loads(staged.content)
    existing["evaluation_results"][0]["score_details"]["score"] = 71
    existing["model_info"]["additional_details"]["open"] = False
    api.files[(RESULTS, staged.canonical_path)] = json.dumps(existing).encode()

    inspected = reviewer.show(submission_id=SUBMISSION)
    assert inspected.canonical_observations[0].conflict
    with pytest.raises(ReviewError):
        reviewer.decide(
            submission_id=SUBMISSION,
            outcome="accepted",
            reviewer="maintainer",
            plan_fingerprint=inspected.plan_fingerprint,
        )
    assert api.files[(RESULTS, staged.canonical_path)] == json.dumps(existing).encode()
    assert broker_calls == []
    assert not _decision_paths(api)


def test_approval_replaces_strictly_older_same_identity_and_archives_bytes() -> None:
    """A newer same-identity result replaces only after preserving its predecessor."""
    api, reviewer, _ = _reviewer()
    report = reviewer.show(SUBMISSION)
    staged = report.records[0]
    predecessor_record = json.loads(staged.content)
    predecessor_record["eval_library"]["version"] = "17.0.0"
    predecessor_record["eval_timestamp"] = 10
    predecessor_record["evaluation_results"][0]["score_details"]["score"] = 79
    predecessor = json.dumps(predecessor_record).encode()
    api.files[(RESULTS, staged.canonical_path)] = predecessor

    report = reviewer.show(SUBMISSION)
    assert report.canonical_observations[0].replacement
    reviewer.decide(
        SUBMISSION, "accepted", "maintainer", plan_fingerprint=report.plan_fingerprint
    )

    digest = hashlib.sha256(predecessor).hexdigest()
    archive = f"volunteer/predecessors/{SUBMISSION}/{digest}.json"
    assert api.files[(STAGING, archive)] == predecessor
    assert api.files[(RESULTS, staged.canonical_path)] == staged.content

    del api.files[(STAGING, archive)]
    retry_report = reviewer.show(SUBMISSION)
    with pytest.raises(ReviewError, match="archive is missing"):
        reviewer.decide(
            SUBMISSION,
            "accepted",
            "maintainer",
            plan_fingerprint=retry_report.plan_fingerprint,
        )


def test_archive_failure_prevents_all_canonical_uploads() -> None:
    """No destination is replaced when preserving its predecessor fails."""
    api, reviewer, _ = _reviewer(record_count=2)
    predecessors = _seed_older_results(api=api, reviewer=reviewer)
    report = reviewer.show(submission_id=SUBMISSION)
    api.fail_predecessor_upload = True
    with pytest.raises(RuntimeError, match="archive interruption"):
        reviewer.decide(
            submission_id=SUBMISSION,
            outcome="accepted",
            reviewer="maintainer",
            plan_fingerprint=report.plan_fingerprint,
        )
    assert api.result_uploads == 0
    assert {
        path: content
        for (bucket, path), content in api.files.items()
        if bucket == RESULTS
    } == predecessors
    api.fail_predecessor_upload = False
    reviewer.decide(
        submission_id=SUBMISSION,
        outcome="accepted",
        reviewer="maintainer",
        plan_fingerprint=report.plan_fingerprint,
    )
    assert api.result_uploads == 2


def test_canonical_collision_prevents_decision_and_broker() -> None:
    """Different canonical bytes block all terminal side effects."""
    api, reviewer, broker_calls = _reviewer()
    report = reviewer.show(SUBMISSION)
    api.files[(RESULTS, report.records[0].canonical_path)] = b"different"

    with pytest.raises(ReviewError, match="collision"):
        reviewer.decide(SUBMISSION, "accepted", "maintainer")

    assert broker_calls == []
    assert not _decision_paths(api)


def test_canonical_conflict_can_be_inspected_and_rejected() -> None:
    """A conflicting destination blocks acceptance, not inspection or rejection."""
    api, reviewer, _ = _reviewer()
    record = reviewer.show(submission_id=SUBMISSION).records[0]
    api.files[(RESULTS, record.canonical_path)] = b"invalid existing record"
    report = reviewer.show(submission_id=SUBMISSION)
    assert report.canonical_observations[0].conflict
    reviewer.decide(submission_id=SUBMISSION, outcome="rejected", reviewer="maintainer")
    assert api.files[(RESULTS, record.canonical_path)] == b"invalid existing record"
    assert reviewer.list_pending_submissions() == []


def test_collected_canary_must_be_privately_scoreable_before_approval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unavailable private scorer cannot approve claimed collected evidence.

    Args:
        monkeypatch:
            Pytest fixture for replacing dependencies during the test.
    """
    _, reviewer, _ = _reviewer()
    report = reviewer.show(SUBMISSION)
    canary = dataclasses.replace(
        report.records[0], identity=("org/model", "contamination-canary-da", None, None)
    )
    monkeypatch.setattr(
        reviewer,
        "show",
        lambda submission_id, replace_existing=False: dataclasses.replace(
            report, records=(canary,)
        ),
    )
    monkeypatch.setattr(review, "_has_collected_canary", lambda records: True)
    monkeypatch.setattr(
        review,
        "process_contamination_canaries",
        lambda records: ([], records, set(), {"status": "unavailable", "models": []}),
    )

    with pytest.raises(ReviewError, match="could not be validated"):
        reviewer.decide(SUBMISSION, "accepted", "maintainer")


def test_completed_acceptance_retry_ignores_later_canonical_results() -> None:
    """A completed retry does not republish after canonical state advances."""
    api, reviewer, broker_calls = _reviewer()
    reviewer.decide(SUBMISSION, "accepted", "maintainer")
    initial_uploads = list(api.uploads)

    canonical_path = next(path for bucket, path in api.files if bucket == RESULTS)
    advanced = json.loads(api.files[(RESULTS, canonical_path)])
    advanced["eval_library"]["version"] = "19.0.0"
    api.files[(RESULTS, canonical_path)] = json.dumps(advanced).encode()

    reviewer.decide(SUBMISSION, "accepted", "another-reviewer")

    assert api.uploads == initial_uploads
    assert broker_calls == [(12, SUBMISSION, "accepted")]


@pytest.mark.parametrize("corrupt", [False, True])
def test_completed_retry_rejects_missing_or_corrupt_predecessor_archive(
    corrupt: bool,
) -> None:
    """A completed decision still requires intact predecessor evidence.

    Args:
        corrupt: Whether to corrupt rather than remove the archived bytes.
    """
    api, reviewer, _ = _reviewer(record_count=2)
    predecessors = _seed_older_results(api=api, reviewer=reviewer)
    report = reviewer.show(submission_id=SUBMISSION)
    reviewer.decide(
        submission_id=SUBMISSION,
        outcome="accepted",
        reviewer="maintainer",
        plan_fingerprint=report.plan_fingerprint,
    )
    digest = hashlib.sha256(predecessors[report.records[0].canonical_path]).hexdigest()
    archive = (STAGING, f"volunteer/predecessors/{SUBMISSION}/{digest}.json")
    if corrupt:
        api.files[archive] = b"corrupted"
    else:
        del api.files[archive]
    uploads = list(api.uploads)

    with pytest.raises(ReviewError, match="archive|Archive"):
        reviewer.decide(SUBMISSION, "accepted", "another-reviewer")

    assert api.uploads == uploads


def test_concurrent_decisions_use_first_server_metadata() -> None:
    """Concurrent reviewers use one server-bound decision byte sequence."""
    reservation_order: list[str] = []
    bound: list[BrokerReservationResult] = []
    lock = threading.Lock()
    ready = threading.Barrier(2)
    server_times = {"alice": "2026-09-06T12:00:00Z", "bob": "2026-09-06T12:01:00Z"}

    def reserve(
        issue: int,
        submission: str,
        outcome: str,
        reviewer: str,
        records: list[dict[str, str]],
        decision_digest: str | None,
    ) -> BrokerReservationResult:
        """Reserve for this test.

        Args:
            issue:
                Issue supplied to the test.
            submission:
                Submission supplied to the test.
            outcome:
                Outcome supplied to the test.
            reviewer:
                Reviewer supplied to the test.
            records:
                Records supplied to the test.
            decision_digest:
                Decision digest supplied to the test.

        Returns:
            The value returned by the test helper.
        """
        with lock:
            reservation_order.append(reviewer)
            if not bound:
                bound.append(
                    BrokerReservationResult(
                        token="reservation",
                        decision_reviewer=reviewer,
                        decision_created_at=server_times[reviewer],
                    )
                )
        ready.wait()
        return bound[0]

    api, reviewer, broker_calls = _reviewer(reserver=reserve)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(reviewer.decide, SUBMISSION, "rejected", identity)
            for identity in ("alice", "bob")
        ]
        for future in futures:
            future.result()

    decision = _decision_content(api)
    decision_object = json.loads(decision)
    first_reviewer = reservation_order[0]
    assert decision_object["reviewer"] == first_reviewer
    assert decision_object["decided_at"] == server_times[first_reviewer]
    decision_paths = _decision_paths(api)
    decision_writes = [
        content
        for bucket, path, content in api.uploaded_content
        if bucket == STAGING and path in decision_paths
    ]
    assert len(decision_writes) == 1
    assert len(set(decision_writes)) == 1
    assert len(broker_calls) == 2


def test_conflicting_terminal_decisions_remain_pending() -> None:
    """Conflicting valid outcomes cannot hide a submission from preflight."""
    api, reviewer, _ = _reviewer()

    _store_decision(api=api, decision=_decision_for(reviewer=reviewer))
    _store_decision(
        api=api, decision=_decision_for(reviewer=reviewer, outcome="rejected")
    )

    assert [summary[0] for summary in reviewer.list_pending_submissions()] == [
        SUBMISSION
    ]


def _decision_for(
    reviewer: VolunteerReviewer, outcome: str = "accepted"
) -> dict[str, object]:
    """Decision for for this test.

    Args:
        reviewer:
            Reviewer supplied to the test.
        outcome (optional):
            Outcome supplied to the test. Defaults to 'accepted'.

    Returns:
        The value returned by the test helper.
    """
    report = reviewer.show(submission_id=SUBMISSION)
    return {
        "artifact": "volunteer-review-decision/v1",
        "decided_at": "2026-09-06T12:00:00Z",
        "immutable": True,
        "issue_number": report.issue_number,
        "outcome": outcome,
        "records": [
            {
                "identity": list(record.identity),
                "digest": record.digest,
                "canonical_path": record.canonical_path,
            }
            for record in report.records
        ],
        "reasons": [],
        "reviewer": "maintainer",
        "submission_id": report.submission_id,
        "protocol_version": "volunteer-worker/v1",
        "warnings": list(report.warnings),
    }


def _store_decision(
    api: FakeHfApi, decision: dict[str, object], path_digest: str | None = None
) -> None:
    """Store decision for this test.

    Args:
        api:
            Api supplied to the test.
        decision:
            Decision supplied to the test.
        path_digest (optional):
            Path digest supplied to the test. Defaults to None.
    """
    content = (
        json.dumps(decision, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")
    digest = hashlib.sha256(content).hexdigest()
    path_digest = path_digest or digest
    api.files[(STAGING, f"volunteer/decisions/{SUBMISSION}/{path_digest}.json")] = (
        content
    )


def test_corrupted_staged_bytes_are_rejected() -> None:
    """Exact digest validation rejects altered staged content."""
    api, reviewer, _ = _reviewer()
    path = _result_paths(api)[0]
    api.files[(STAGING, path)] += b" "

    with pytest.raises(ReviewError, match="SHA256"):
        reviewer.show(SUBMISSION)


def _result_paths(api: FakeHfApi) -> list[str]:
    """Result paths for this test.

    Args:
        api:
            Api supplied to the test.

    Returns:
        The value returned by the test helper.
    """
    return [
        path for bucket, path in api.files if bucket == STAGING and "/results/" in path
    ]


def test_decision_persistence_failure_prevents_canonical_write() -> None:
    """Canonical results are untouched when the decision cannot be verified."""
    api, reviewer, broker_calls = _reviewer()
    api.fail_decision_upload = True

    with pytest.raises(RuntimeError, match="decision interruption"):
        reviewer.decide(SUBMISSION, "accepted", "maintainer")

    assert not [key for key in api.files if key[0] == RESULTS]
    assert broker_calls == []


@pytest.mark.parametrize(
    ("outcome", "expected"), [("rejected", ["org/model"]), ("accepted", [])]
)
def test_durable_model_inventory_includes_only_verified_rejections(
    outcome: str, expected: list[str]
) -> None:
    """The public inventory derives exclusions only from rejected artifacts."""
    api, reviewer, _ = _reviewer()
    _store_decision(api=api, decision=_decision_for(reviewer=reviewer, outcome=outcome))

    assert reviewer.list_rejected_models() == expected


def test_durable_rejected_model_inventory_fails_closed_on_collisions() -> None:
    """Conflicting durable decisions cannot produce a trusted exclusion list."""
    api, reviewer, _ = _reviewer()
    _store_decision(api=api, decision=_decision_for(reviewer=reviewer))
    _store_decision(
        api=api, decision=_decision_for(reviewer=reviewer, outcome="rejected")
    )

    with pytest.raises(ReviewError, match="Conflicting decision"):
        reviewer.list_rejected_models()


def test_existing_decision_is_authoritative_after_reservation_expiry() -> None:
    """A same-outcome retry does not rewrite broker-bound decision metadata."""
    reservations: list[str] = []

    def reserve(
        issue: int,
        submission: str,
        outcome: str,
        reviewer: str,
        records: list[dict[str, str]],
        decision_digest: str | None,
    ) -> BrokerReservationResult:
        """Reserve for this test.

        Args:
            issue:
                Issue supplied to the test.
            submission:
                Submission supplied to the test.
            outcome:
                Outcome supplied to the test.
            reviewer:
                Reviewer supplied to the test.
            records:
                Records supplied to the test.
            decision_digest:
                Decision digest supplied to the test.

        Returns:
            The value returned by the test helper.
        """
        reservations.append(outcome)
        attempt = len(reservations)
        return BrokerReservationResult(
            token=f"reservation-{attempt}",
            decision_reviewer=f"reviewer-{attempt}",
            decision_created_at=f"2026-09-06T12:0{attempt}:00Z",
        )

    api, reviewer, broker_calls = _reviewer(reserver=reserve)
    reviewer.decide(SUBMISSION, "rejected", "alice")
    decision = _decision_content(api)
    # Resume an unreceipted decision rather than a completed local replay.
    digest = hashlib.sha256(decision).hexdigest()
    del api.files[(STAGING, f"volunteer/completions/{SUBMISSION}/{digest}.json")]

    reviewer.decide(SUBMISSION, "rejected", "bob")

    assert reservations == ["rejected", "rejected"]
    assert _decision_content(api) == decision
    assert broker_calls == [(12, SUBMISSION, "rejected"), (12, SUBMISSION, "rejected")]


def test_existing_identical_canonical_result_is_idempotent() -> None:
    """An identical destination requires no predecessor archive or replacement."""
    api, reviewer, _ = _reviewer()
    report = reviewer.show(submission_id=SUBMISSION)
    record = report.records[0]
    api.files[(RESULTS, record.canonical_path)] = record.content
    reviewer.decide(submission_id=SUBMISSION, outcome="accepted", reviewer="maintainer")
    decision = _decision_content(api=api)
    reviewer.decide(submission_id=SUBMISSION, outcome="accepted", reviewer="maintainer")
    assert _decision_content(api=api) == decision
    assert not [
        key for key in api.files if key[1].startswith("volunteer/predecessors/")
    ]


def test_expired_reservation_cannot_change_durable_decision() -> None:
    """An expired accepted decision still blocks a new rejected reservation."""
    reservations: list[str] = []

    def reserve(
        issue: int,
        submission: str,
        outcome: str,
        reviewer: str,
        records: list[dict[str, str]],
        decision_digest: str | None,
    ) -> BrokerReservationResult:
        """Reserve for this test.

        Args:
            issue:
                Issue supplied to the test.
            submission:
                Submission supplied to the test.
            outcome:
                Outcome supplied to the test.
            reviewer:
                Reviewer supplied to the test.
            records:
                Records supplied to the test.
            decision_digest:
                Decision digest supplied to the test.

        Returns:
            The value returned by the test helper.
        """
        reservations.append(outcome)
        attempt = len(reservations)
        return BrokerReservationResult(
            token=f"reservation-{attempt}",
            decision_reviewer=f"reviewer-{attempt}",
            decision_created_at=f"2026-09-06T12:0{attempt}:00Z",
        )

    api, reviewer, broker_calls = _reviewer(record_count=2, reserver=reserve)
    api.fail_result_upload_number = 2
    with pytest.raises(RuntimeError, match="interruption"):
        reviewer.decide(SUBMISSION, "accepted", "maintainer")

    api.fail_result_upload_number = None
    uploads_before_reject = list(api.uploads)
    with pytest.raises(ReviewError, match="opposite"):
        reviewer.decide(SUBMISSION, "rejected", "maintainer")

    assert reservations == ["accepted"]
    assert api.uploads == uploads_before_reject
    reviewer.decide(SUBMISSION, "accepted", "maintainer")
    assert reservations == ["accepted", "accepted"]
    assert len([key for key in api.files if key[0] == RESULTS]) == 2
    assert broker_calls == [(12, SUBMISSION, "accepted")]


def test_explicit_choice_does_not_override_malformed_canonical() -> None:
    """Choosing submitted results does not turn malformed storage into a valid plan."""
    api, reviewer, _ = _reviewer()
    record = reviewer.show(SUBMISSION).records[0]
    api.files[(RESULTS, record.canonical_path)] = b"{}"
    selected = reviewer.show(SUBMISSION, replace_existing=True)
    assert selected.canonical_observations[0].conflict
    with pytest.raises(ReviewError):
        reviewer.decide(
            SUBMISSION,
            "accepted",
            "maintainer",
            replace_existing=True,
            plan_fingerprint=selected.plan_fingerprint,
        )


def test_explicit_choice_rejects_changed_predecessor() -> None:
    """An overwrite confirmation cannot authorise a different canonical predecessor."""
    api, reviewer, calls = _reviewer()
    record = reviewer.show(SUBMISSION).records[0]
    stored = json.loads(record.content)
    stored["evaluation_results"][0]["score_details"]["score"] = 1.0
    api.files[(RESULTS, record.canonical_path)] = json.dumps(stored).encode()
    selected = reviewer.show(SUBMISSION, replace_existing=True)
    stored["evaluation_results"][0]["score_details"]["score"] = 2.0
    changed = json.dumps(stored).encode()
    api.files[(RESULTS, record.canonical_path)] = changed
    with pytest.raises(ReviewError):
        reviewer.decide(
            SUBMISSION,
            "accepted",
            "maintainer",
            replace_existing=True,
            plan_fingerprint=selected.plan_fingerprint,
        )
    assert api.files[(RESULTS, record.canonical_path)] == changed
    assert calls == []


@pytest.mark.parametrize("interrupted", [False, True])
def test_explicit_submitted_choice_archives_and_resumes(interrupted: bool) -> None:
    """Explicit choices publish exact bytes and resume original plans."""
    api, reviewer, _ = _reviewer(record_count=2)
    initial = reviewer.show(submission_id=SUBMISSION)
    originals: dict[str, bytes] = {}
    for record in initial.records:
        stored = json.loads(record.content)
        stored["evaluation_results"][0]["score_details"]["score"] = 12.345
        content = json.dumps(stored).encode()
        originals[record.canonical_path] = content
        api.files[(RESULTS, record.canonical_path)] = content
    ordinary = reviewer.show(submission_id=SUBMISSION)
    assert all(o.conflict for o in ordinary.canonical_observations)
    selected = reviewer.show(submission_id=SUBMISSION, replace_existing=True)
    assert all(
        o.replacement and not o.conflict for o in selected.canonical_observations
    )
    with pytest.raises(ReviewError):
        reviewer.decide(SUBMISSION, "accepted", "maintainer", replace_existing=True)
    if interrupted:
        api.fail_result_upload_number = 2
        with pytest.raises(RuntimeError):
            reviewer.decide(
                SUBMISSION,
                "accepted",
                "maintainer",
                replace_existing=True,
                plan_fingerprint=selected.plan_fingerprint,
            )
        api.fail_result_upload_number = None
    reviewer.decide(
        SUBMISSION,
        "accepted",
        "maintainer",
        replace_existing=True,
        plan_fingerprint=selected.plan_fingerprint,
    )
    for record in initial.records:
        assert api.files[(RESULTS, record.canonical_path)] == record.content
        old = originals[record.canonical_path]
        digest = hashlib.sha256(old).hexdigest()
        archive = f"volunteer/predecessors/{SUBMISSION}/{digest}.json"
        assert api.files[(STAGING, archive)] == old
    assert reviewer.list_pending_submissions() == []


def test_failed_samples_are_reported_but_do_not_block_approval() -> None:
    """Non-zero raw failures remain visible and do not block maintainer approval."""
    api, reviewer, _ = _reviewer(failed_instances=2)

    report = reviewer.show(SUBMISSION)
    assert any("2 failed instances" in warning for warning in report.warnings)
    reviewer.decide(SUBMISSION, "accepted", "maintainer")
    assert _decision_paths(api)


def test_failure_count_manifest_claim_must_match_staged_record() -> None:
    """The manifest cannot understate failures in immutable result bytes."""
    api, reviewer, _ = _reviewer(failed_instances=1)
    manifest_path = f"volunteer/manifests/{SUBMISSION}.json"
    manifest = json.loads(api.files[(STAGING, manifest_path)])
    manifest["automated_checks"]["failed_instances"] = 0
    _store_manifest(api=api, manifest=manifest)

    with pytest.raises(ReviewError, match="failed_instances count is inconsistent"):
        reviewer.show(SUBMISSION)


def test_grouping_uses_only_headers_before_model_review() -> None:
    """Grouping works without downloading or validating any staged result bytes."""
    api, reviewer, _ = _reviewer()
    manifest = _manifest(api=api)
    other = dict(manifest, submission_id="other-language", language="ro")
    third = dict(manifest, submission_id="other-model", model={"id": "another/model"})
    api.files[(STAGING, "volunteer/manifests/other-language.json")] = json.dumps(
        other
    ).encode()
    api.files[(STAGING, "volunteer/manifests/other-model.json")] = json.dumps(
        third
    ).encode()
    for key in list(api.files):
        if "/results/" in key[1]:
            del api.files[key]
    api.download_batches.clear()
    assert reviewer.group_submissions_by_model(
        submission_ids=[SUBMISSION, "other-model", "other-language"]
    ) == [[SUBMISSION, "other-language"], ["other-model"]]
    assert all(
        "/manifests/" in path for batch in api.download_batches for _, path in batch
    )


def _manifest(api: FakeHfApi) -> dict[str, object]:
    """Manifest for this test.

    Args:
        api:
            Api supplied to the test.

    Returns:
        The value returned by the test helper.
    """
    return json.loads(api.files[(STAGING, f"volunteer/manifests/{SUBMISSION}.json")])


def test_historical_manifest_missing_language_group_is_rejected() -> None:
    """A manifest without a top-level language group is invalid."""
    api, reviewer, _ = _reviewer()
    manifest = _manifest(api)
    manifest.pop("language_group")
    _store_manifest(api, manifest)

    with pytest.raises(ReviewError, match="language_group"):
        reviewer.show(SUBMISSION)


def test_historical_review_accepts_empty_invalid_outcomes() -> None:
    """An empty optional field preserves historical review evidence."""
    api, reviewer, _ = _reviewer()
    manifest = _manifest(api=api)
    manifest["invalid_benchmarks"] = []
    _store_manifest(api=api, manifest=manifest)

    report = reviewer.show(submission_id=SUBMISSION)

    assert report.expected_identities == (("org/model", "dataset-0", False, False),)
    assert len(report.records) == 1


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ({"protocol_version": "volunteer-worker/v1", "status": "absent"}, "absent"),
        (
            {
                "protocol_version": "volunteer-worker/v1",
                "status": "reserved",
                "decision_digest": "d" * 64,
            },
            "reserved",
        ),
        (
            {
                "protocol_version": "volunteer-worker/v1",
                "status": "terminal",
                "decision_digest": "d" * 64,
            },
            "terminal",
        ),
        ({"status": "terminal", "decision_digest": "d" * 64}, None),
        ({"protocol_version": "wrong", "status": "absent"}, None),
        ({"protocol_version": "volunteer-worker/v1", "status": "accepted"}, None),
        ({"protocol_version": "volunteer-worker/v1", "status": "terminal"}, None),
        (
            {
                "protocol_version": "volunteer-worker/v1",
                "status": "reserved",
                "decision_digest": "e" * 64,
            },
            None,
        ),
        (
            {
                "protocol_version": "volunteer-worker/v1",
                "status": "terminal",
                "decision_digest": "e" * 64,
            },
            None,
        ),
        ([], None),
    ],
)
def test_inspect_with_broker_validates_response_evidence(
    monkeypatch: pytest.MonkeyPatch, body: object, expected: BrokerStatus | None
) -> None:
    """Validate the complete status envelope and bound digest over public transport.

    Args:
        monkeypatch: Fixture replacing broker credentials and HTTP transport.
        body: Broker response JSON.
        expected: Valid status, or None for a response that must fail closed.
    """
    records = [{"identity": "identity", "canonical_path": "path", "digest": "a" * 64}]

    class Response:
        """In-memory response for the read-only broker transport."""

        def __enter__(self) -> Response:
            """Enter the response context.

            Returns:
                This response.
            """
            return self

        def __exit__(self, *args: object) -> None:
            """Leave the response context.

            Args:
                args: Context exit arguments.
            """

        def read(self) -> bytes:
            """Encode the configured JSON response.

            Returns:
                UTF-8 JSON response bytes.
            """
            return json.dumps(body).encode()

    def urlopen(request: urllib.request.Request, timeout: int) -> Response:
        """Verify the authenticated read-only status request.

        Args:
            request: Outgoing broker request.
            timeout: HTTP timeout in seconds.

        Returns:
            The configured response.
        """
        assert request.full_url == (
            "https://api.euroeval.com/api/worker/promotion-status"
        )
        assert request.method == "POST"
        assert request.unredirected_hdrs["X-promotion-secret"] == "secret"
        assert timeout == 30
        assert isinstance(request.data, bytes)
        assert json.loads(request.data) == {
            "protocol_version": "volunteer-worker/v1",
            "issue_number": 12,
            "submission_id": SUBMISSION,
            "outcome": "accepted",
            "records": records,
            "decision_digest": "d" * 64,
        }
        return Response()

    monkeypatch.setenv("VOLUNTEER_PROMOTION_SECRET", "secret")
    monkeypatch.delenv("VOLUNTEER_BROKER_PROMOTION_STATUS_URL", raising=False)
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    if expected is None:
        with pytest.raises(ReviewError, match="status"):
            inspect_with_broker(
                issue_number=12,
                submission_id=SUBMISSION,
                outcome="accepted",
                records=records,
                decision_digest="d" * 64,
            )
    else:
        assert (
            inspect_with_broker(
                issue_number=12,
                submission_id=SUBMISSION,
                outcome="accepted",
                records=records,
                decision_digest="d" * 64,
            )
            == expected
        )


def test_inspection_batches_staged_and_canonical_records() -> None:
    """Checking several datasets uses bulk evidence downloads, not per-record calls."""
    api, reviewer, _ = _reviewer(record_count=3)
    initial = reviewer.show(SUBMISSION)
    for record in initial.records:
        api.files[(RESULTS, record.canonical_path)] = record.content
    api.download_batches.clear()
    reviewer.show(SUBMISSION)
    staged = [
        batch
        for batch in api.download_batches
        if any("/results/" in path for _, path in batch)
    ]
    canonical = [
        batch
        for batch in api.download_batches
        if any(bucket == RESULTS for bucket, _ in batch)
    ]
    assert len(staged) == len(canonical) == 1
    assert len(staged[0]) == len(canonical[0]) == 3


def test_invalid_claims_bind_confirmation_and_durable_decision() -> None:
    """Changed failure reasons invalidate approval and remain in decision evidence."""
    api, reviewer, _ = _reviewer(record_count=2)
    manifest = _manifest(api=api)
    scope = t.cast(dict[str, object], manifest.pop("expected_scope"))
    plan = t.cast(list[list[str]], scope["allowed_identity_suffix_sets"])[0]
    manifest["applicable_identity_suffixes"] = plan
    manifest["matched_identity_suffixes"] = plan
    manifest["reused_results"] = []
    claims = [{"identity_suffix": plan[-1], "reason": "Invalid output labels"}]
    manifest["invalid_benchmarks"] = claims
    t.cast(list[dict[str, object]], manifest["results"]).pop()
    t.cast(dict[str, object], manifest["automated_checks"])["result_count"] = 1
    _store_manifest(api=api, manifest=manifest)
    original = reviewer.show(submission_id=SUBMISSION)

    claims[0]["reason"] = "No valid iterations"
    _store_manifest(api=api, manifest=manifest)
    current = reviewer.show(submission_id=SUBMISSION)
    assert current.plan_fingerprint != original.plan_fingerprint
    with pytest.raises(ReviewError):
        reviewer.decide(
            submission_id=SUBMISSION,
            outcome="accepted",
            reviewer="maintainer",
            plan_fingerprint=original.plan_fingerprint,
        )
    assert api.uploads == []

    reviewer.decide(
        submission_id=SUBMISSION,
        outcome="accepted",
        reviewer="maintainer",
        plan_fingerprint=current.plan_fingerprint,
    )
    decision = json.loads(_decision_content(api))
    assert decision["invalid_benchmarks"] == claims
    assert len([key for key in api.files if key[0] == RESULTS]) == 1


@pytest.mark.parametrize(
    "failure",
    [
        "not_list",
        "not_object",
        "empty_reason",
        "long_reason",
        "extra_field",
        "noncanonical",
        "numeric_flag",
        "canary",
        "canary_variant",
        "duplicate",
        "outside_plan",
        "scored_overlap",
        "canonical_overlap",
        "missing_outcome",
        "missing_canary",
        "no_scored_record",
        "historical_scope",
    ],
)
def test_invalid_outcome_claims_fail_closed(failure: str) -> None:
    """Invalid claims cannot replace scored evidence or weaken review safeguards.

    Args:
        failure:
            Malformed claim or missing evidence to exercise.
    """
    api, reviewer, _ = _reviewer(record_count=2)
    manifest = _manifest(api=api)
    scope = t.cast(dict[str, object], manifest["expected_scope"])
    plan = t.cast(list[list[str]], scope["allowed_identity_suffix_sets"])[0]
    if failure != "historical_scope":
        manifest.pop("expected_scope")
        manifest["applicable_identity_suffixes"] = plan
    manifest["matched_identity_suffixes"] = plan
    manifest["reused_results"] = []
    claim: dict[str, object] = {
        "identity_suffix": plan[1],
        "reason": "Dataset is incompatible",
    }
    manifest["invalid_benchmarks"] = [claim]
    entries = t.cast(list[dict[str, object]], manifest["results"])
    invalid_entry = entries.pop()
    checks = t.cast(dict[str, object], manifest["automated_checks"])
    checks["result_count"] = 1
    if failure == "not_list":
        manifest["invalid_benchmarks"] = None
    elif failure == "not_object":
        manifest["invalid_benchmarks"] = [plan[1]]
    elif failure == "empty_reason":
        claim["reason"] = "   "
    elif failure == "long_reason":
        claim["reason"] = "x" * 513
    elif failure == "extra_field":
        claim["score"] = 0
    elif failure == "noncanonical":
        claim["identity_suffix"] = '["dataset-1", false, false]'
    elif failure == "numeric_flag":
        claim["identity_suffix"] = '["dataset-1",0,false]'
    elif failure in {"canary", "canary_variant"}:
        dataset = (
            "contamination-canary" if failure == "canary" else "contamination-canary-da"
        )
        claim["identity_suffix"] = json.dumps(
            [dataset, None, None], separators=(",", ":")
        )
    elif failure == "duplicate":
        manifest["invalid_benchmarks"] = [claim, dict(claim)]
    elif failure == "outside_plan":
        claim["identity_suffix"] = '["other",false,false]'
    elif failure == "scored_overlap":
        entries.append(invalid_entry)
        checks["result_count"] = 2
    elif failure == "canonical_overlap":
        manifest["canonical_covered_identity_suffixes"] = [plan[1]]
        api.files[(RESULTS, "org_model/dataset-1__test__zeroshot.json")] = api.files[
            (STAGING, str(invalid_entry["path"]))
        ]
    elif failure == "missing_outcome":
        manifest["invalid_benchmarks"] = []
    elif failure == "missing_canary":
        manifest["contamination_canary"] = {"status": "required"}
    elif failure == "no_scored_record":
        entries.clear()
        checks["result_count"] = 0
        manifest["invalid_benchmarks"] = [
            {"identity_suffix": suffix, "reason": "Dataset is incompatible"}
            for suffix in plan
        ]
    _store_manifest(api=api, manifest=manifest)

    with pytest.raises(ReviewError):
        reviewer.show(submission_id=SUBMISSION)

    assert api.uploads == []


@pytest.mark.parametrize("canonical_coverage", [False, True])
def test_invalid_outcomes_account_for_plan_without_result_evidence(
    canonical_coverage: bool,
) -> None:
    """Failure claims complete accounting without creating publishable records.

    Args:
        canonical_coverage:
            Whether a separate scored record is already canonical.
    """
    api, reviewer, _ = _reviewer(record_count=3 if canonical_coverage else 2)
    manifest = _manifest(api=api)
    scope = t.cast(dict[str, object], manifest.pop("expected_scope"))
    plan = t.cast(list[list[str]], scope["allowed_identity_suffix_sets"])[0]
    manifest["applicable_identity_suffixes"] = plan
    manifest["matched_identity_suffixes"] = plan
    manifest["reused_results"] = []
    manifest["invalid_benchmarks"] = [
        {"identity_suffix": plan[-1], "reason": "Dataset is incompatible"}
    ]
    entries = t.cast(list[dict[str, object]], manifest["results"])
    entries.pop()
    if canonical_coverage:
        covered = entries.pop()
        manifest["canonical_covered_identity_suffixes"] = [plan[1]]
        api.files[(RESULTS, "org_model/dataset-1__test__zeroshot.json")] = api.files[
            (STAGING, str(covered["path"]))
        ]
    checks = t.cast(dict[str, object], manifest["automated_checks"])
    checks["result_count"] = 1
    _store_manifest(api=api, manifest=manifest)

    report = reviewer.show(submission_id=SUBMISSION)

    assert report.expected_identities == tuple(
        ("org/model", f"dataset-{index}", False, False)
        for index in range(2 if canonical_coverage else 1)
    )
    assert tuple(record.identity for record in report.records) == (
        ("org/model", "dataset-0", False, False),
    )
    assert api.uploads == []


@pytest.mark.parametrize(
    ("mutation", "path_digest"),
    [
        (lambda decision: decision.update(records=["invalid"]), None),
        (lambda decision: decision.update(submission_id="other-submission"), None),
        (
            lambda decision: t.cast(list[dict[str, object]], decision["records"])[
                0
            ].update(digest="0" * 64),
            None,
        ),
        (lambda decision: None, "0" * 64),
    ],
)
def test_invalid_terminal_decisions_remain_pending(
    mutation: t.Callable[[dict[str, object]], None], path_digest: str | None
) -> None:
    """Terminal detection applies the complete decision integrity checks.

    Args:
        mutation:
            Mutation supplied to the test.
        path_digest:
            Path digest supplied to the test.
    """
    api, reviewer, _ = _reviewer()
    decision = _decision_for(reviewer=reviewer)
    mutation(decision)

    _store_decision(api=api, decision=decision, path_digest=path_digest)

    assert [summary[0] for summary in reviewer.list_pending_submissions()] == [
        SUBMISSION
    ]


def test_inventory_batches_manifests_and_lists_decisions_once() -> None:
    """Inventory fetches all manifests together and scans decisions once."""
    api, reviewer, _ = _reviewer(record_count=1)
    manifest_path = next(
        path
        for bucket, path in api.files
        if bucket == STAGING and "/manifests/" in path
    )
    manifest = json.loads(api.files[(STAGING, manifest_path)])
    manifest["submission_id"] = "submission-two"
    api.files[(STAGING, "volunteer/manifests/submission-two.json")] = json.dumps(
        manifest
    ).encode()
    api.download_batches.clear()
    api.tree_prefixes.clear()

    pending = reviewer.list_pending_submissions()

    assert {summary[0] for summary in pending} == {SUBMISSION, "submission-two"}
    manifest_batches = [
        batch
        for batch in api.download_batches
        if batch and all("/manifests/" in path for _, path in batch)
    ]
    assert len(manifest_batches) == 1
    assert len(manifest_batches[0]) == 2
    assert api.tree_prefixes.count("volunteer/decisions") == 1

    manifest["submission_id"] = "submission-three"
    api.files[(STAGING, "volunteer/manifests/submission-three.json")] = json.dumps(
        manifest
    ).encode()
    api.download_batches.clear()
    api.tree_prefixes.clear()
    assert {summary[0] for summary in reviewer.list_pending_submissions()} == {
        SUBMISSION,
        "submission-two",
        "submission-three",
    }
    assert api.tree_prefixes.count("volunteer/decisions") == 1


def test_inventory_receipt_skips_result_payload_reads() -> None:
    """A completed decision avoids reopening staged payloads in pending inventory."""
    api, reviewer, _ = _reviewer()
    reviewer.decide(SUBMISSION, "rejected", "maintainer")
    api.download_batches.clear()

    assert reviewer.list_pending_submissions() == []
    assert not any(
        "/results/" in path for batch in api.download_batches for _, path in batch
    )


def test_inventory_verifies_in_batches_of_at_most_ten() -> None:
    """Large inventories use bounded downloads and preserve every pending submission."""
    api, reviewer, _ = _reviewer()
    manifest = _manifest(api=api)
    for index in range(24):
        clone = dict(manifest, submission_id=f"batch-submission-{index}")
        path = f"volunteer/manifests/batch-submission-{index}.json"
        api.files[(STAGING, path)] = json.dumps(clone).encode()
    api.download_batches.clear()
    assert len(reviewer.list_pending_submissions()) == 25
    assert [len(batch) for batch in api.download_batches] == [10, 10, 5]


def test_legacy_decision_cannot_adopt_a_new_replacement_plan() -> None:
    """A legacy partial approval may resume insertion, not an unconfirmed overwrite."""
    api, reviewer, _ = _reviewer(record_count=2)
    report = reviewer.show(submission_id=SUBMISSION)
    api.fail_result_upload_number = 2
    with pytest.raises(RuntimeError, match="interruption"):
        reviewer.decide(
            submission_id=SUBMISSION, outcome="accepted", reviewer="maintainer"
        )
    path = _decision_paths(api=api)[0]
    decision = json.loads(api.files.pop((STAGING, path)))
    for field in ("canonical_plan", "canonical_plan_fingerprint", "predecessors"):
        del decision[field]
    content = (
        json.dumps(decision, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()
    digest = hashlib.sha256(content).hexdigest()
    api.files[(STAGING, f"volunteer/decisions/{SUBMISSION}/{digest}.json")] = content
    pending = report.records[1]
    old = json.loads(pending.content)
    old["eval_library"]["version"] = "17.0.0"
    old["eval_timestamp"] = 10
    old["evaluation_results"][0]["score_details"]["score"] = 79
    unexpected = json.dumps(old).encode()
    api.files[(RESULTS, pending.canonical_path)] = unexpected
    uploads = list(api.uploads)
    api.fail_result_upload_number = None
    with pytest.raises(ReviewError, match="Legacy decision"):
        reviewer.decide(
            submission_id=SUBMISSION,
            outcome="accepted",
            reviewer="maintainer",
            plan_fingerprint=reviewer.show(submission_id=SUBMISSION).plan_fingerprint,
        )
    assert api.files[(RESULTS, pending.canonical_path)] == unexpected
    assert api.uploads == uploads


@pytest.mark.parametrize("outcome", ["accepted", "rejected"])
def test_list_pending_submissions_filters_terminal_decisions(outcome: str) -> None:
    """Inventory excludes valid accepted and rejected decisions.

    Args:
        outcome:
            Outcome supplied to the test.
    """
    api, reviewer, _ = _reviewer()

    assert [summary[0] for summary in reviewer.list_pending_submissions()] == [
        SUBMISSION
    ]

    _store_decision(api=api, decision=_decision_for(reviewer=reviewer, outcome=outcome))
    api.tree_prefixes.clear()

    assert reviewer.list_pending_submissions() == []
    decision_listings = [
        prefix
        for prefix in api.tree_prefixes
        if prefix.startswith("volunteer/decisions")
    ]
    assert decision_listings == ["volunteer/decisions"]
    assert len(reviewer.list_submissions()) == 1

    api.tree_prefixes.clear()
    reviewer.show(submission_id=SUBMISSION)
    assert f"volunteer/decisions/{SUBMISSION}" in api.tree_prefixes


def test_malformed_decision_remains_pending() -> None:
    """A malformed decision marker cannot hide a submission from preflight."""
    api, reviewer, _ = _reviewer()
    api.files[(STAGING, f"volunteer/decisions/{SUBMISSION}/bad.json")] = b"{}"

    assert [summary[0] for summary in reviewer.list_pending_submissions()] == [
        SUBMISSION
    ]


def test_malformed_json_decision_remains_pending() -> None:
    """Malformed JSON cannot hide a submission from preflight."""
    api, reviewer, _ = _reviewer()
    api.files[(STAGING, f"volunteer/decisions/{SUBMISSION}/bad.json")] = b"{"

    assert [summary[0] for summary in reviewer.list_pending_submissions()] == [
        SUBMISSION
    ]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("open", "true"),
        ("commercially_licensed", 0),
        ("trained_from_scratch", None),
        ("additional_details", None),
        ("additional_details", ["not", "an", "object"]),
    ],
)
def test_malformed_precious_metadata_blocks_acceptance_before_side_effects(
    field: str, value: object
) -> None:
    """Malformed supplied metadata cannot reserve, decide, or promote."""
    api, reviewer, broker_calls = _reviewer()
    manifest = _manifest(api)
    entry = t.cast(list[dict[str, object]], manifest["results"])[0]
    original_path = t.cast(str, entry["path"])
    record = json.loads(api.files[(STAGING, original_path)])
    details = record["model_info"]["additional_details"]
    if field == "additional_details":
        record["model_info"][field] = value
    else:
        details[field] = value
    content = json.dumps(record, ensure_ascii=False).encode("utf-8")
    digest = hashlib.sha256(content).hexdigest()
    path = f"volunteer/submissions/{SUBMISSION}/results/{digest}.json"
    api.files[(STAGING, path)] = content
    entry["path"] = path
    entry["digest"] = digest
    _store_manifest(api=api, manifest=manifest)

    with pytest.raises(ReviewError):
        reviewer.decide(SUBMISSION, "accepted", "maintainer")

    assert not _decision_paths(api)
    assert broker_calls == []
    assert not [key for key in api.files if key[0] == RESULTS]


@pytest.mark.parametrize("language_group", ["sv", 42, ["da"]])
def test_manifest_forged_language_group_is_rejected(language_group: object) -> None:
    """A top-level language group must not contradict the trusted scope.

    Args:
        language_group:
            Language group supplied to the test.
    """
    api, reviewer, _ = _reviewer()
    manifest = _manifest(api)
    manifest["language_group"] = language_group
    _store_manifest(api, manifest)

    with pytest.raises(ReviewError, match="language_group"):
        reviewer.show(SUBMISSION)


def test_manifest_language_group_is_valid_in_real_flow() -> None:
    """A trusted language group survives review and promotion."""
    api, reviewer, broker_calls = _reviewer()

    report = reviewer.show(SUBMISSION)
    assert report.provenance["language_group"] == (
        "Scandinavian languages (Danish, Faroese, Icelandic, Norwegian, Swedish)"
    )
    reviewer.decide(SUBMISSION, "accepted", "maintainer")

    assert broker_calls == [(12, SUBMISSION, "accepted")]
    assert [key for key in api.files if key[0] == RESULTS]


def test_manifest_matches_one_historical_scope_alternative() -> None:
    """Review reports expose the alternative selected by actual results."""
    api, reviewer, _ = _reviewer()
    manifest = _manifest(api=api)
    expected_scope = t.cast(dict[str, object], manifest["expected_scope"])
    suffixes = t.cast(list[list[str]], expected_scope["allowed_identity_suffix_sets"])[
        0
    ]
    expected_scope["allowed_identity_suffix_sets"] = [
        suffixes,
        ['["other",false,false]'],
    ]
    manifest["matched_identity_suffixes"] = suffixes
    _store_manifest(api=api, manifest=manifest)

    report = reviewer.show(submission_id=SUBMISSION)

    assert len(report.expected_identities) == 1
    assert report.expected_identities[0][1] == "dataset-0"


@pytest.mark.parametrize(
    "failure",
    [
        "forged_original",
        "missing_original",
        "missing_covered",
        "duplicate_covered",
        "outside_snapshot",
        "missing_partition",
        "missing_record",
        "wrong_revision",
        "missing_revision",
        "old_version",
        "old_development_version",
        "malformed_version",
        "wrong_identity",
        "wrong_library",
        "malformed_record",
        "malformed_details",
        "malformed_covered",
        "malformed_original",
        "missing_canary",
    ],
)
def test_manifest_partial_scope_fails_closed(failure: str) -> None:
    """Untrusted scope omissions and unavailable coverage cannot pass review.

    Args:
        failure:
            Forged proof or incompatible canonical evidence to inject.
    """
    api, reviewer, _ = _reviewer(record_count=2)
    manifest = _manifest(api=api)
    _narrow_manifest(api=api, manifest=manifest)
    scope = t.cast(dict[str, object], manifest["expected_scope"])
    key = (RESULTS, "org_model/dataset-1__test__zeroshot.json")
    record = json.loads(api.files[key])
    if failure == "forged_original":
        scope["original_identity_suffix_sets"] = scope["allowed_identity_suffix_sets"]
    elif failure == "missing_original":
        scope.pop("original_identity_suffix_sets")
    elif failure == "missing_covered":
        scope.pop("covered_identity_suffixes")
    elif failure == "duplicate_covered":
        scope["covered_identity_suffixes"] = ['["dataset-1",false,false]'] * 2
    elif failure == "outside_snapshot":
        scope["covered_identity_suffixes"] = ['["forged",false,false]']
    elif failure == "missing_partition":
        scope["covered_identity_suffixes"] = []
    elif failure == "missing_canary":
        manifest["contamination_canary"] = {"status": "required"}
    elif failure == "wrong_revision":
        record["model_info"]["revision"] = "e" * 40
    elif failure == "missing_revision":
        record["model_info"].pop("revision")
    elif failure == "old_version":
        record["eval_library"]["version"] = "18.0.9"
    elif failure == "old_development_version":
        manifest["euroeval_version"] = "18.1.0.dev5"
        record["eval_library"]["version"] = "18.1.0.dev4"
    elif failure == "malformed_version":
        record["eval_library"]["version"] = "latest"
    elif failure == "wrong_identity":
        record["eval_library"]["additional_details"]["dataset"] = "forged"
    elif failure == "wrong_library":
        record["eval_library"]["name"] = "other"
    elif failure == "malformed_record":
        record["schema_version"] = "bad"
    elif failure == "malformed_details":
        record["eval_library"]["additional_details"] = None
    elif failure == "malformed_covered":
        scope["covered_identity_suffixes"] = "dataset-1"
    elif failure == "malformed_original":
        scope["original_identity_suffix_sets"] = []
    api.files[key] = json.dumps(record).encode()
    if failure == "missing_record":
        del api.files[key]
    _store_manifest(api=api, manifest=manifest)

    with pytest.raises(ReviewError):
        reviewer.show(submission_id=SUBMISSION)
    assert api.uploads == []


def _narrow_manifest(api: FakeHfApi, manifest: dict[str, object]) -> None:
    """Replace one official result with independently readable canonical coverage.

    Args:
        api:
            In-memory bucket adapter containing staged records.
        manifest:
            Two-result full-scope manifest to narrow in place.
    """
    scope = t.cast(dict[str, object], manifest["expected_scope"])
    original = t.cast(list[list[str]], scope["allowed_identity_suffix_sets"])
    scope["original_identity_suffix_sets"] = original
    scope["allowed_identity_suffix_sets"] = [[original[0][0]]]
    scope["covered_identity_suffixes"] = [original[0][1]]
    manifest["matched_identity_suffixes"] = [original[0][0]]
    entries = t.cast(list[dict[str, object]], manifest["results"])
    covered = entries.pop()
    record = json.loads(api.files[(STAGING, str(covered["path"]))])
    # Coverage accepts raw canonical EEE, not staged volunteer-only metadata.
    record["model_info"].pop("additional_details")
    record["eval_library"]["additional_details"].pop("raw_results")
    api.files[(RESULTS, "org_model/dataset-1__test__zeroshot.json")] = json.dumps(
        record
    ).encode()
    automated = t.cast(dict[str, object], manifest["automated_checks"])
    automated["result_count"] = len(entries)


@pytest.mark.parametrize("version", ["18.1.0.dev0", "18.1.0.dev9", "18.2.0", "19.0.0"])
def test_manifest_partial_scope_validates_canonical_coverage(version: str) -> None:
    """Current compatible canonical evidence supports narrowed submissions.

    Args:
        version:
            Same or newer canonical EuroEval version.
    """
    api, reviewer, _ = _reviewer(record_count=2)
    manifest = _manifest(api=api)
    _narrow_manifest(api=api, manifest=manifest)
    key = (RESULTS, "org_model/dataset-1__test__zeroshot.json")
    record = json.loads(api.files[key])
    record["eval_library"]["version"] = version
    api.files[key] = json.dumps(record).encode()
    _store_manifest(api=api, manifest=manifest)

    report = reviewer.show(submission_id=SUBMISSION)

    assert report.expected_identities == (("org/model", "dataset-0", False, False),)
    assert len(report.records) == 1
    assert api.uploads == []


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("invalid_mode", ["absent", "mixed", "only"])
def test_manifest_scope_alternative_excludes_required_canary(
    partial: bool, invalid_mode: str
) -> None:
    """A private canary accompanies but does not alter the matched result scope.

    Args:
        partial:
            Whether canonical coverage has narrowed the ordinary scope.
        invalid_mode:
            Whether failure claims accompany or replace ordinary scored evidence.
    """
    api, reviewer, _ = _reviewer(record_count=2 if partial else 1)
    manifest = _manifest(api=api)
    if partial:
        _narrow_manifest(api=api, manifest=manifest)
    canary_record = _record(dataset="contamination-canary-da")
    library = t.cast(dict[str, object], canary_record["eval_library"])
    details = t.cast(dict[str, object], library["additional_details"])
    details.update(
        {
            "task": "contamination-detection",
            "few_shot": None,
            "validation_split": None,
            "contamination_canary_evidence": json.dumps(
                status_evidence(
                    model_id="org/model",
                    requested_revision="d" * 40,
                    resolved_revision="d" * 40,
                    backend="vllm:instruction_tuned",
                    status="unsupported",
                    reason="backend_unsupported",
                ).to_dict(),
                separators=(",", ":"),
            ),
        }
    )
    content = json.dumps(canary_record, ensure_ascii=False).encode("utf-8")
    digest = hashlib.sha256(content).hexdigest()
    path = f"volunteer/submissions/{SUBMISSION}/results/{digest}.json"
    api.files[(STAGING, path)] = content
    entries = t.cast(list[dict[str, object]], manifest["results"])
    entries.append(
        {
            "digest": digest,
            "identity": json.dumps(
                ["org/model", "contamination-canary-da", None, None],
                separators=(",", ":"),
            ),
            "path": path,
            "warnings": [],
        }
    )
    manifest["contamination_canary"] = {
        "status": "required",
        "protocol_version": "canary/v1",
        "corpus_revision": "revision",
        "corpus_sha256": "a" * 64,
    }
    automated = t.cast(dict[str, object], manifest["automated_checks"])
    automated["result_count"] = 2
    if invalid_mode != "absent":
        scope = t.cast(dict[str, object], manifest["expected_scope"])
        alternatives = t.cast(list[list[str]], scope["allowed_identity_suffix_sets"])
        plan = [*alternatives[0], '["invalid-dataset",false,false]']
        manifest["applicable_identity_suffixes"] = plan
        manifest["matched_identity_suffixes"] = plan
        invalid_suffixes = plan[1:]
        if invalid_mode == "only":
            entries.pop(0)
            automated["result_count"] = 1
            invalid_suffixes = plan
        manifest["invalid_benchmarks"] = [
            {"identity_suffix": suffix, "reason": "Dataset is incompatible"}
            for suffix in invalid_suffixes
        ]
    _store_manifest(api=api, manifest=manifest)

    if invalid_mode == "only":
        with pytest.raises(ReviewError):
            reviewer.show(submission_id=SUBMISSION)
        assert api.uploads == []
        return

    report = reviewer.show(submission_id=SUBMISSION)

    assert len(report.records) == 2
    assert report.expected_identities == (("org/model", "dataset-0", False, False),)
    reviewer.decide(submission_id=SUBMISSION, outcome="accepted", reviewer="maintainer")
    assert len([key for key in api.files if key[0] == RESULTS]) == (2 if partial else 1)
    assert reviewer.list_pending_submissions() == []


def test_manifest_scope_mismatch_is_rejected() -> None:
    """Expected and actual canonical identities must match."""
    api, reviewer, _ = _reviewer()
    manifest = _manifest(api)
    expected_scope = t.cast(dict[str, object], manifest["expected_scope"])
    expected_scope["allowed_identity_suffix_sets"] = [['["other",false,false]']]
    _store_manifest(api, manifest)

    with pytest.raises(ReviewError, match="identities differ"):
        reviewer.show(SUBMISSION)


def test_nested_and_alternative_failure_counts_are_reported() -> None:
    """Nested raw counts and aggregate placements match broker validation."""
    api, reviewer, _ = _reviewer(failed_instances=2)
    manifest_path = f"volunteer/manifests/{SUBMISSION}.json"
    manifest = json.loads(api.files[(STAGING, manifest_path)])
    entry = manifest["results"][0]
    record = json.loads(api.files[(STAGING, entry["path"])])
    details = record["eval_library"]["additional_details"]
    details["raw_results"] = json.dumps(
        [
            {
                "result": {
                    "metrics": {
                        "first": {"failed_instances": [{}, {}]},
                        "second": {"failed_instances": [{}, {}]},
                    }
                }
            }
        ]
    )
    details.pop("num_failed_instances")
    record.pop("num_failed_instances", None)
    content = json.dumps(record, ensure_ascii=False).encode("utf-8")
    digest = hashlib.sha256(content).hexdigest()
    path = f"volunteer/submissions/{SUBMISSION}/results/{digest}.json"
    api.files[(STAGING, path)] = content
    entry["path"] = path
    entry["digest"] = digest
    _store_manifest(api=api, manifest=manifest)
    assert any(
        "2 failed instances" in warning
        for warning in reviewer.show(SUBMISSION).warnings
    )

    details["raw_results"] = "[]"
    details["failed_instances"] = [{}, {}, {}]
    record["num_failed_instances"] = 3
    record["failed_instances"] = [{}, {}, {}]
    evaluation = record["evaluation_results"][0]
    evaluation["score_details"]["details"] = {"num_failed_instances": "3"}
    content = json.dumps(record, ensure_ascii=False).encode("utf-8")
    digest = hashlib.sha256(content).hexdigest()
    path = f"volunteer/submissions/{SUBMISSION}/results/{digest}.json"
    api.files[(STAGING, path)] = content
    entry["path"] = path
    entry["digest"] = digest
    manifest["automated_checks"]["failed_instances"] = 3
    _store_manifest(api=api, manifest=manifest)
    assert any(
        "3 failed instances" in warning
        for warning in reviewer.show(SUBMISSION).warnings
    )


def test_opposite_concurrent_decisions_fail_closed_before_canonical_writes() -> None:
    """Content-addressed races leave both immutable outcomes unpromoted."""
    reservations = iter(("accepted-token", "rejected-token"))
    bind_barrier = threading.Barrier(2)

    def reserve(
        issue: int,
        submission: str,
        outcome: str,
        reviewer: str,
        records: list[dict[str, str]],
        decision_digest: str | None,
    ) -> BrokerReservationResult:
        """Reserve for this test.

        Args:
            issue:
                Issue supplied to the test.
            submission:
                Submission supplied to the test.
            outcome:
                Outcome supplied to the test.
            reviewer:
                Reviewer supplied to the test.
            records:
                Records supplied to the test.
            decision_digest:
                Decision digest supplied to the test.

        Returns:
            The value returned by the test helper.
        """
        return BrokerReservationResult(
            token=next(reservations),
            decision_reviewer=reviewer,
            decision_created_at="2026-09-06T12:00:00Z",
        )

    def bind(
        issue: int,
        submission: str,
        outcome: str,
        token: str,
        digest: str,
        records: list[dict[str, str]],
    ) -> str:
        """Bind for this test.

        Args:
            issue:
                Issue supplied to the test.
            submission:
                Submission supplied to the test.
            outcome:
                Outcome supplied to the test.
            token:
                Token supplied to the test.
            digest:
                Digest supplied to the test.
            records:
                Records supplied to the test.

        Returns:
            The value returned by the test helper.
        """
        bind_barrier.wait()
        return token

    api, reviewer, broker_calls = _reviewer(reserver=reserve, binder=bind)
    api.decision_upload_barrier = threading.Barrier(2)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(reviewer.decide, SUBMISSION, outcome, "maintainer")
            for outcome in ("accepted", "rejected")
        ]
        errors = [future.exception() for future in futures]

    assert all(isinstance(error, ReviewError) for error in errors)
    decision_paths = _decision_paths(api)
    assert len(decision_paths) == 2
    outcomes = {
        json.loads(api.files[(STAGING, path)][:-1])["outcome"]
        for path in decision_paths
    }
    assert outcomes == {"accepted", "rejected"}
    assert not [key for key in api.files if key[0] == RESULTS]
    assert broker_calls == []


def test_partial_approve_resumes_and_is_idempotent() -> None:
    """Approval resumes partial uploads and preserves its decision artifact."""
    api, reviewer, broker_calls = _reviewer(record_count=2)
    api.fail_result_upload_number = 2

    with pytest.raises(RuntimeError, match="interruption"):
        reviewer.decide(SUBMISSION, "accepted", "maintainer")
    assert len([key for key in api.files if key[0] == RESULTS]) == 1
    assert [item[0] for item in reviewer.list_pending_submissions()] == [SUBMISSION]

    api.fail_result_upload_number = None
    reviewer.decide(SUBMISSION, "accepted", "maintainer")
    assert reviewer.list_pending_submissions() == []
    decision = _decision_content(api)
    decision_digest = hashlib.sha256(decision).hexdigest()
    receipt_path = f"volunteer/completions/{SUBMISSION}/{decision_digest}.json"
    receipt = json.loads(api.files[(STAGING, receipt_path)])
    assert receipt == {
        "protocol": "volunteer-worker/v1",
        "submission": SUBMISSION,
        "outcome": "accepted",
        "decision_digest": decision_digest,
    }
    reviewer.decide(SUBMISSION, "accepted", "another-reviewer")

    assert _decision_content(api) == decision
    assert len([key for key in api.files if key[0] == RESULTS]) == 2
    assert broker_calls == [(12, SUBMISSION, "accepted")]


@pytest.mark.parametrize("fresh_confirmation", [False, True])
def test_partial_insertion_cannot_adopt_unconfirmed_predecessor(
    fresh_confirmation: bool,
) -> None:
    """A retry cannot change an insertion into a replacement.

    Args:
        fresh_confirmation:
            Whether to provide a newly displayed fingerprint.
    """
    api, reviewer, _ = _reviewer(record_count=2)
    report = reviewer.show(submission_id=SUBMISSION)
    api.fail_result_upload_number = 2
    with pytest.raises(RuntimeError, match="interruption"):
        reviewer.decide(
            submission_id=SUBMISSION,
            outcome="accepted",
            reviewer="maintainer",
            plan_fingerprint=report.plan_fingerprint,
        )
    pending = report.records[1]
    old = json.loads(pending.content)
    old["eval_library"]["version"] = "17.0.0"
    unexpected = json.dumps(old).encode()
    api.files[(RESULTS, pending.canonical_path)] = unexpected
    fingerprint = (
        reviewer.show(submission_id=SUBMISSION).plan_fingerprint
        if fresh_confirmation
        else report.plan_fingerprint
    )
    uploads = list(api.uploads)
    api.fail_result_upload_number = None
    with pytest.raises(ReviewError, match="changed"):
        reviewer.decide(
            submission_id=SUBMISSION,
            outcome="accepted",
            reviewer="maintainer",
            plan_fingerprint=fingerprint,
        )
    assert api.files[(RESULTS, pending.canonical_path)] == unexpected
    assert api.uploads == uploads


def test_partial_replacement_resumes_original_plan() -> None:
    """A partial replacement resumes without rewriting the original decision."""
    api, reviewer, _ = _reviewer(record_count=2)
    predecessors = _seed_older_results(api=api, reviewer=reviewer)
    report = reviewer.show(submission_id=SUBMISSION)
    api.fail_result_upload_number = 2
    with pytest.raises(RuntimeError, match="interruption"):
        reviewer.decide(
            submission_id=SUBMISSION,
            outcome="accepted",
            reviewer="maintainer",
            plan_fingerprint=report.plan_fingerprint,
        )
    decision = _decision_content(api=api)
    retry_report = reviewer.show(submission_id=SUBMISSION)
    assert retry_report.plan_fingerprint == report.plan_fingerprint
    assert retry_report.canonical_observations == report.canonical_observations
    api.fail_result_upload_number = None
    reviewer.decide(
        submission_id=SUBMISSION,
        outcome="accepted",
        reviewer="another-maintainer",
        plan_fingerprint=retry_report.plan_fingerprint,
    )
    assert _decision_content(api=api) == decision
    for record in report.records:
        old = predecessors[record.canonical_path]
        digest = hashlib.sha256(old).hexdigest()
        assert (
            api.files[(STAGING, f"volunteer/predecessors/{SUBMISSION}/{digest}.json")]
            == old
        )
        assert api.files[(RESULTS, record.canonical_path)] == record.content


def test_pending_inventory_does_not_download_staged_results() -> None:
    """Submissions without decisions remain pending without result downloads."""
    api, reviewer, _ = _reviewer(record_count=3)
    api.downloads.clear()

    assert [summary[0] for summary in reviewer.list_pending_submissions()] == [
        SUBMISSION
    ]
    assert all(
        path.startswith("volunteer/manifests/")
        for bucket, path in api.downloads
        if bucket == STAGING
    )
    assert not [bucket for bucket, _ in api.downloads if bucket == RESULTS]


@pytest.mark.parametrize(
    "mutation", ["fingerprint", "predecessors", "missing", "disposition"]
)
def test_persisted_plan_corruption_blocks_recovery(mutation: str) -> None:
    """Decision validation binds the complete plan and preservation references.

    Args:
        mutation:
            Persisted plan field to corrupt.
    """
    api, reviewer, _ = _reviewer()
    _seed_older_results(api=api, reviewer=reviewer)
    report = reviewer.show(submission_id=SUBMISSION)
    reviewer.decide(
        submission_id=SUBMISSION,
        outcome="accepted",
        reviewer="maintainer",
        plan_fingerprint=report.plan_fingerprint,
    )
    old_path = _decision_paths(api=api)[0]
    decision = json.loads(api.files.pop((STAGING, old_path)))
    if mutation == "fingerprint":
        decision["canonical_plan_fingerprint"] = "0" * 64
    elif mutation == "predecessors":
        decision["predecessors"] = []
    elif mutation == "missing":
        decision["canonical_plan"] = []
    else:
        decision["canonical_plan"][0]["disposition"] = "write"
    content = (
        json.dumps(decision, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode()
    digest = hashlib.sha256(content).hexdigest()
    api.files[(STAGING, f"volunteer/decisions/{SUBMISSION}/{digest}.json")] = content
    uploads = list(api.uploads)
    assert [entry[0] for entry in reviewer.list_pending_submissions()] == [SUBMISSION]
    with pytest.raises(ReviewError):
        reviewer.decide(
            submission_id=SUBMISSION, outcome="accepted", reviewer="maintainer"
        )
    assert api.uploads == uploads


def test_private_canary_record_is_not_promoted_to_public_results() -> None:
    """Completion-bearing evidence remains in private staging after approval."""
    api, reviewer, _ = _reviewer()
    report = reviewer.show(SUBMISSION)
    ordinary = report.records[0]
    canary_content = b"private canary evidence"
    canary = dataclasses.replace(
        ordinary,
        identity=("org/model", "contamination-canary-da", None, None),
        digest=hashlib.sha256(canary_content).hexdigest(),
        canonical_path="org_model/contamination-canary-da__test__zeroshot.json",
        content=canary_content,
    )

    with reviewer.publisher.session() as publication:
        reviewer._promote_records(  # noqa: SLF001 - focused promotion boundary test
            dataclasses.replace(report, records=(ordinary, canary)),
            publication=publication,
        )

    assert (RESULTS, ordinary.canonical_path) in api.files
    assert (RESULTS, canary.canonical_path) not in api.files


def test_processed_eee_validator_still_requires_all_precious_metadata() -> None:
    """Downstream processed leaderboard validation remains strict."""
    api, _, _ = _reviewer()
    manifest = _manifest(api)
    entry = t.cast(list[dict[str, object]], manifest["results"])[0]
    path = t.cast(str, entry["path"])
    record = json.loads(api.files[(STAGING, path)])
    details = record["model_info"]["additional_details"]
    details.pop("commercially_licensed")
    with pytest.raises(ValueError, match="missing precious metadata"):
        validate_eee_record(record=record)


def test_read_many_returns_exact_bytes_and_handles_empty_and_missing() -> None:
    """Bulk reads preserve exact bytes and reject missing objects."""
    api = FakeHfApi()
    api.files[(STAGING, "one")] = b"\\x00exact\\xff"
    store = BucketStore(
        api=t.cast(BucketApi, api), token="token", staging_bucket=STAGING
    )

    assert store.read_many(bucket=STAGING, paths=["one"]) == {"one": b"\\x00exact\\xff"}
    assert store.read_many(bucket=STAGING, paths=[]) == {}
    with pytest.raises(ReviewError):
        store.read_many(bucket=STAGING, paths=["missing"])


def test_reject_is_idempotent_and_opposite_decision_fails() -> None:
    """Rejection retries safely while the opposite outcome is forbidden."""
    api, reviewer, broker_calls = _reviewer()
    reviewer.decide(SUBMISSION, "rejected", "maintainer", ["implausible scores"])
    decision = _decision_content(api)
    reviewer.decide(SUBMISSION, "rejected", "maintainer", ["implausible scores"])

    assert _decision_content(api) == decision
    assert not [key for key in api.files if key[0] == RESULTS]
    assert broker_calls == [(12, SUBMISSION, "rejected")]
    with pytest.raises(ReviewError, match="opposite"):
        reviewer.decide(SUBMISSION, "accepted", "maintainer")


@pytest.mark.parametrize(
    ("version", "evaluation_timestamp", "replacement"),
    [
        ("17.0.0", 10, True),
        ("18.1.0.dev4", 19, True),
        ("18.1.0.dev4", 20, False),
        ("18.1.0.dev4", 21, False),
        ("19.0.0", 10, True),
    ],
)
def test_replacement_uses_strict_existing_result_order(
    version: str, evaluation_timestamp: int, replacement: bool
) -> None:
    """Only newer evaluation evidence can replace canonical bytes.

    Args:
        version:
            Existing library version, which does not determine precedence.
        evaluation_timestamp:
            Existing evaluation timestamp.
        replacement:
            Whether the staged record strictly outranks the existing record.
    """
    api, reviewer, _ = _reviewer()
    record = reviewer.show(submission_id=SUBMISSION).records[0]
    old = json.loads(record.content)
    old["eval_library"]["version"] = version
    old["eval_timestamp"] = evaluation_timestamp
    old["evaluation_results"][0]["score_details"]["score"] = 79
    api.files[(RESULTS, record.canonical_path)] = json.dumps(old).encode()
    report = reviewer.show(submission_id=SUBMISSION)
    assert report.canonical_observations[0].replacement is replacement
    assert bool(report.canonical_observations[0].conflict) is not replacement
    assert not api.uploads


def test_resume_uses_the_first_bound_decision_metadata() -> None:
    """A retry by another reviewer preserves the first decision metadata."""
    bound = BrokerReservationResult(
        token="reservation",
        decision_reviewer="alice",
        decision_created_at="2026-09-06T12:00:00Z",
    )
    reservation_reviewers: list[str] = []

    def reserve(
        issue: int,
        submission: str,
        outcome: str,
        reviewer: str,
        records: list[dict[str, str]],
        decision_digest: str | None,
    ) -> BrokerReservationResult:
        """Reserve for this test.

        Args:
            issue:
                Issue supplied to the test.
            submission:
                Submission supplied to the test.
            outcome:
                Outcome supplied to the test.
            reviewer:
                Reviewer supplied to the test.
            records:
                Records supplied to the test.
            decision_digest:
                Decision digest supplied to the test.

        Returns:
            The value returned by the test helper.
        """
        reservation_reviewers.append(reviewer)
        return bound

    api, reviewer, _ = _reviewer(reserver=reserve)
    reviewer.decide(SUBMISSION, "rejected", "alice")
    decision = _decision_content(api)
    # Resume an unreceipted decision rather than a completed local replay.
    digest = hashlib.sha256(decision).hexdigest()
    del api.files[(STAGING, f"volunteer/completions/{SUBMISSION}/{digest}.json")]
    reviewer.decide(SUBMISSION, "rejected", "bob")

    assert _decision_content(api) == decision
    assert reservation_reviewers == ["alice", "bob"]


def test_retry_recovers_missing_archive_only_from_original_canonical_bytes() -> None:
    """Recovery can preserve a missing archive while the exact predecessor remains."""
    api, reviewer, _ = _reviewer()
    predecessors = _seed_older_results(api=api, reviewer=reviewer)
    report = reviewer.show(submission_id=SUBMISSION)
    api.fail_result_upload_number = 1
    with pytest.raises(RuntimeError, match="interruption"):
        reviewer.decide(
            submission_id=SUBMISSION,
            outcome="accepted",
            reviewer="maintainer",
            plan_fingerprint=report.plan_fingerprint,
        )
    old = predecessors[report.records[0].canonical_path]
    digest = hashlib.sha256(old).hexdigest()
    key = (STAGING, f"volunteer/predecessors/{SUBMISSION}/{digest}.json")
    del api.files[key]
    api.fail_result_upload_number = None
    reviewer.decide(
        submission_id=SUBMISSION,
        outcome="accepted",
        reviewer="maintainer",
        plan_fingerprint=report.plan_fingerprint,
    )
    assert api.files[key] == old
    assert (
        api.files[(RESULTS, report.records[0].canonical_path)]
        == report.records[0].content
    )


@pytest.mark.parametrize("corrupt", [False, True])
def test_retry_revalidates_completed_replacement_archives(corrupt: bool) -> None:
    """Recovery verifies predecessor evidence even for completed destinations.

    Args:
        corrupt:
            Whether to corrupt rather than remove the archive.
    """
    api, reviewer, _ = _reviewer(record_count=2)
    predecessors = _seed_older_results(api=api, reviewer=reviewer)
    report = reviewer.show(submission_id=SUBMISSION)
    api.fail_result_upload_number = 2
    with pytest.raises(RuntimeError, match="interruption"):
        reviewer.decide(
            submission_id=SUBMISSION,
            outcome="accepted",
            reviewer="maintainer",
            plan_fingerprint=report.plan_fingerprint,
        )
    digest = hashlib.sha256(predecessors[report.records[0].canonical_path]).hexdigest()
    key = (STAGING, f"volunteer/predecessors/{SUBMISSION}/{digest}.json")
    if corrupt:
        api.files[key] = b"corrupted"
    else:
        del api.files[key]
    uploads = list(api.uploads)
    api.fail_result_upload_number = None
    with pytest.raises(ReviewError, match="archive|Archive"):
        reviewer.decide(
            submission_id=SUBMISSION,
            outcome="accepted",
            reviewer="maintainer",
            plan_fingerprint=report.plan_fingerprint,
        )
    assert api.uploads == uploads


def test_review_accepts_release_labels_and_diagnostic_scope_changes() -> None:
    """Equivalent work remains reviewable after release and diagnostic changes."""
    api, reviewer, _ = _reviewer()
    manifest = _manifest(api=api)
    manifest["euroeval_version"] = "18.6.0.dev0"
    expected_scope = t.cast(dict[str, object], manifest["expected_scope"])
    expected_scope["policy_version"] = "older-policy-label"
    expected_scope["warnings"] = ["Historical diagnostic"]
    groups = t.cast(list[str], expected_scope["task_groups"])
    expected_scope["task_groups"] = groups[::-1]
    _store_manifest(api=api, manifest=manifest)

    report = reviewer.show(submission_id=SUBMISSION)

    assert report.expected_identities == (("org/model", "dataset-0", False, False),)
    assert len(report.records) == 1


def test_review_renewal_round_trip_includes_bound_digest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Send the bound decision digest in the broker renewal envelope.

    Args:
        monkeypatch:
            Pytest fixture for replacing dependencies during the test.
    """
    requests: list[dict[str, object]] = []

    class Response:
        """Fake HTTP response used by the broker request test."""

        def __enter__(self) -> "Response":
            """Enter the response context.

            Returns:
                This response object.
            """
            return self

        def __exit__(self, *args: object) -> None:
            """Exit the response context.

            Args:
                args:
                    Context-manager exception details.

            Returns:
                None.
            """
            return None

        def read(self) -> bytes:
            """Serialise the fake broker response.

            Returns:
                The response body encoded as JSON bytes.
            """
            return json.dumps(
                {
                    "protocol_version": "volunteer-worker/v1",
                    "status": "reserved",
                    "token": "reservation",
                }
            ).encode()

    def urlopen(request: urllib.request.Request, timeout: int) -> Response:
        """Urlopen for this test.

        Args:
            request:
                Pytest request for parametrised fixture setup.
            timeout:
                Timeout supplied to the test.

        Returns:
            The value returned by the test helper.
        """
        assert timeout == 30
        requests.append(json.loads(request.data.decode()))
        return Response()

    monkeypatch.setenv("VOLUNTEER_PROMOTION_SECRET", "secret")
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    digest = "a" * 64
    records = [
        {
            "identity": '["org/model","dataset",false,false]',
            "canonical_path": "org_model/dataset__test__zeroshot.json",
            "digest": "b" * 64,
        }
    ]

    assert (
        renew_with_broker(
            12,
            SUBMISSION,
            "accepted",
            "reservation",
            records,
            digest,
            "publication-owner",
            RESULTS,
        )
        == "reservation"
    )
    assert requests[0]["decision_digest"] == digest
    assert requests[0]["reservation_token"] == "reservation"


@pytest.mark.parametrize(
    "case",
    [
        "complete",
        "historical_plan",
        "omitted_result",
        "canonical_coverage",
        "forged_coverage",
        "duplicate_coverage",
        "missing_plan",
        "malformed_plan",
        "wrong_language_group",
    ],
)
def test_review_uses_frozen_runtime_plan_without_policy(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """New manifests require exact coverage of their frozen runtime identities.

    Args:
        case: Complete evidence or the invalid plan/coverage condition to exercise.
        monkeypatch: Environment adapter supplying an unusable obsolete override.
    """
    monkeypatch.setenv("VOLUNTEER_SCOPE_POLICY_JSON", "not JSON")
    api, reviewer, _ = _reviewer(record_count=2)
    manifest = _manifest(api=api)
    scope = t.cast(dict[str, object], manifest.pop("expected_scope"))
    alternatives = t.cast(list[list[str]], scope["allowed_identity_suffix_sets"])
    plan = alternatives[0]
    manifest.pop("language_group")
    manifest["applicable_identity_suffixes"] = plan
    manifest["matched_identity_suffixes"] = plan
    manifest["reused_results"] = []
    manifest["canonical_covered_identity_suffixes"] = []
    entries = t.cast(list[dict[str, object]], manifest["results"])
    checks = t.cast(dict[str, object], manifest["automated_checks"])
    if case == "historical_plan":
        manifest["expected_scope"] = {
            **scope,
            "allowed_identity_suffix_sets": [['["other",false,false]']],
        }
    elif case == "omitted_result":
        entries.pop()
        checks["result_count"] = 1
    elif case == "canonical_coverage":
        covered = entries.pop()
        manifest["canonical_covered_identity_suffixes"] = [plan[1]]
        api.files[(RESULTS, "org_model/dataset-1__test__zeroshot.json")] = api.files[
            (STAGING, str(covered["path"]))
        ]
        checks["result_count"] = 1
    elif case == "forged_coverage":
        manifest["canonical_covered_identity_suffixes"] = ['["forged",false,false]']
        api.files[(RESULTS, "org_model/forged__test__zeroshot.json")] = json.dumps(
            _record(dataset="forged")
        ).encode()
    elif case == "duplicate_coverage":
        manifest["canonical_covered_identity_suffixes"] = [plan[0]]
        entry = entries[0]
        api.files[(RESULTS, "org_model/dataset-0__test__zeroshot.json")] = api.files[
            (STAGING, str(entry["path"]))
        ]
    elif case == "missing_plan":
        manifest.pop("applicable_identity_suffixes")
    elif case == "malformed_plan":
        manifest["applicable_identity_suffixes"] = ["not JSON"]
    elif case == "wrong_language_group":
        manifest["language_group"] = "Greek"
    _store_manifest(api=api, manifest=manifest)

    if case in {"complete", "canonical_coverage", "historical_plan"}:
        report = reviewer.show(submission_id=SUBMISSION)
        assert set(report.expected_identities) == {
            ("org/model", "dataset-0", False, False),
            ("org/model", "dataset-1", False, False),
        }
        assert len(report.records) == (1 if case == "canonical_coverage" else 2)
    else:
        with pytest.raises(ReviewError):
            reviewer.show(submission_id=SUBMISSION)
        assert api.uploads == []


def test_semantically_identical_canonical_record_is_retained() -> None:
    """Envelope/version differences do not rewrite equivalent canonical evidence."""
    api, reviewer, _ = _reviewer()
    staged = reviewer.show(submission_id=SUBMISSION).records[0]
    stored = json.loads(staged.content)
    stored["eval_library"]["version"] = "17.0.0"
    stored["retrieved_timestamp"] = 123
    content = json.dumps(stored).encode()
    api.files[(RESULTS, staged.canonical_path)] = content

    report = reviewer.show(submission_id=SUBMISSION)
    observation = report.canonical_observations[0]
    assert observation.conflict is None
    assert not observation.replacement

    reviewer.decide(
        SUBMISSION, "accepted", "maintainer", plan_fingerprint=report.plan_fingerprint
    )
    assert api.files[(RESULTS, staged.canonical_path)] == content


def test_show_and_acceptance_allow_raw_records_without_metadata() -> None:
    """Raw records retain exact bytes through promotion before enrichment."""
    api, reviewer, broker_calls = _reviewer(failed_instances=2)
    manifest = _manifest(api)
    entry = t.cast(list[dict[str, object]], manifest["results"])[0]
    old_path = t.cast(str, entry["path"])
    record = json.loads(api.files[(STAGING, old_path)])
    details = record["model_info"]["additional_details"]
    for field in ("commercially_licensed", "open", "trained_from_scratch"):
        details.pop(field)
    record["eval_library"]["version"] = "18.1.0.dev"
    manifest["euroeval_version"] = "18.1.0.dev0"
    content = json.dumps(record, ensure_ascii=False).encode("utf-8")
    digest = hashlib.sha256(content).hexdigest()
    new_path = f"volunteer/submissions/{SUBMISSION}/results/{digest}.json"
    api.files[(STAGING, new_path)] = content
    entry["path"] = new_path
    entry["digest"] = digest
    _store_manifest(api=api, manifest=manifest)

    report = reviewer.show(SUBMISSION)

    assert "2 failed instances (informational)" in report.warnings
    assert any("Missing precious metadata" in warning for warning in report.warnings)
    reviewer.decide(submission_id=SUBMISSION, outcome="accepted", reviewer="maintainer")
    canonical = [
        content for (bucket, _), content in api.files.items() if bucket == RESULTS
    ]
    assert canonical == [content]
    assert hashlib.sha256(canonical[0]).hexdigest() == digest
    assert broker_calls


@pytest.mark.parametrize(
    "case",
    ["clean", "corrupt", "rejected", "incomplete", "invalid_mixed", "invalid_overlap"],
)
def test_show_validates_mixed_provenance_reuse(case: str) -> None:
    """Show accepts verified mixed-version reuse and rejects invalid coverage.

    Args:
        case: Reuse provenance condition to exercise.
    """
    api, reviewer, _ = _reviewer(record_count=2)
    manifest_path = (STAGING, f"volunteer/manifests/{SUBMISSION}.json")
    manifest = json.loads(api.files[manifest_path])
    model = t.cast(dict[str, object], manifest["model"])
    model["revision"] = "main"
    entries = t.cast(list[dict[str, object]], manifest["results"])
    own = entries[0]
    own_record = _record(dataset="dataset-0")
    own_model = t.cast(dict[str, object], own_record["model_info"])
    own_model["revision"] = "main"
    own_bytes = json.dumps(own_record, ensure_ascii=False).encode("utf-8")
    own_digest = hashlib.sha256(own_bytes).hexdigest()
    own_path = f"volunteer/submissions/{SUBMISSION}/results/{own_digest}.json"
    api.files[(STAGING, own_path)] = own_bytes
    own["digest"] = own_digest
    own["path"] = own_path

    source = "source-partial"
    source_record = _record(dataset="dataset-1")
    source_model = t.cast(dict[str, object], source_record["model_info"])
    source_model["revision"] = "d" * 40
    source_library = t.cast(dict[str, object], source_record["eval_library"])
    source_library["version"] = "17.0.0"
    source_bytes = json.dumps(source_record, ensure_ascii=False).encode("utf-8")
    digest = hashlib.sha256(source_bytes).hexdigest()
    source_path = f"volunteer/submissions/{source}/results/{digest}.json"
    api.files[(STAGING, source_path)] = (
        source_bytes[:-1] + b" " if case == "corrupt" else source_bytes
    )
    identity = t.cast(str, entries[1]["identity"])
    source_pointer: dict[str, object] = {
        "source_submission": source,
        "issue_number": 12,
        "verified_contributor": "bob",
        "euroeval_version": "17.0.0",
        "path": source_path,
        "digest": digest,
        "identity": identity,
    }
    model_hash = hashlib.sha256(b"org/model").hexdigest()
    checkpoint_path = f"volunteer/checkpoints/{model_hash}/{source}/{digest}.json"
    checkpoint = {
        **source_pointer,
        "model_id": "org/model",
        "language": "da",
        "worker_version": "1.0.0",
        "image": "sha256:image",
        "lease": {},
        "failed": 0,
    }
    checkpoint_bytes = json.dumps(checkpoint, sort_keys=True).encode("utf-8")
    api.files[(STAGING, checkpoint_path)] = checkpoint_bytes
    manifest["results"] = [own]
    manifest["reused_results"] = [source_pointer]
    expected_scope = t.cast(dict[str, object], manifest.pop("expected_scope"))
    allowed = t.cast(list[list[str]], expected_scope["allowed_identity_suffix_sets"])
    manifest["applicable_identity_suffixes"] = allowed[0]
    manifest["canonical_covered_identity_suffixes"] = []
    manifest["contributors"] = ["alice", "bob"]
    checks = t.cast(dict[str, object], manifest["automated_checks"])
    if case == "incomplete":
        manifest["reused_results"] = []
        checks["result_count"] = 1
    elif case in {"invalid_mixed", "invalid_overlap"}:
        invalid_suffix = (
            '["invalid-dataset",false,false]'
            if case == "invalid_mixed"
            else allowed[0][1]
        )
        if case == "invalid_mixed":
            manifest["applicable_identity_suffixes"] = [*allowed[0], invalid_suffix]
        manifest["invalid_benchmarks"] = [
            {"identity_suffix": invalid_suffix, "reason": "Dataset is incompatible"}
        ]
    _store_manifest(api=api, manifest=manifest)

    if case == "rejected":
        decision = json.dumps(
            {
                "artifact": "volunteer-review-decision/v1",
                "submission_id": source,
                "issue_number": 12,
                "outcome": "rejected",
            },
            sort_keys=True,
        ).encode("utf-8")
        decision_digest = hashlib.sha256(decision).hexdigest()
        api.files[(STAGING, f"volunteer/decisions/{source}/{decision_digest}.json")] = (
            decision
        )

    if case not in {"clean", "invalid_mixed"}:
        with pytest.raises(ReviewError):
            reviewer.show(submission_id=SUBMISSION)
        return

    report = reviewer.show(submission_id=SUBMISSION)
    assert report.expected_identities == (
        ("org/model", "dataset-0", False, False),
        ("org/model", "dataset-1", False, False),
    )
    assert len(report.records) == 2
    assert {record.staged_path for record in report.records} == {own_path, source_path}
    assert {
        json.loads(record.content)["eval_library"]["version"]
        for record in report.records
    } == {"18.1.0.dev4", "17.0.0"}
    assert manifest["reused_results"] == [source_pointer]


def test_stale_canonical_plan_cannot_be_approved() -> None:
    """Canonical drift after inspection requires a fresh human confirmation."""
    api, reviewer, broker_calls = _reviewer()
    report = reviewer.show(SUBMISSION)
    staged = report.records[0]
    previous_record = json.loads(staged.content)
    previous_record["eval_library"]["version"] = "17.0.0"
    api.files[(RESULTS, staged.canonical_path)] = json.dumps(previous_record).encode()
    stale_plan = reviewer.show(SUBMISSION)

    changed_record = json.loads(api.files[(RESULTS, staged.canonical_path)])
    changed_record["eval_library"]["version"] = "17.1.0"
    api.files[(RESULTS, staged.canonical_path)] = json.dumps(changed_record).encode()

    with pytest.raises(ReviewError, match="plan changed"):
        reviewer.decide(
            SUBMISSION,
            "accepted",
            "maintainer",
            plan_fingerprint=stale_plan.plan_fingerprint,
        )
    assert broker_calls == []


@pytest.mark.parametrize("failure", ["network", "evidence"])
def test_status_failure_preserves_unreceipted_decision(
    monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """Status failures leave pending evidence intact before lock acquisition.

    Args:
        monkeypatch: Fixture replacing broker transport and credentials.
        failure: Failure reported by the read-only broker lookup.
    """
    api, reviewer, _ = _reviewer()
    api.fail_result_upload_number = 1
    with pytest.raises(RuntimeError, match="interruption"):
        reviewer.decide(submission_id=SUBMISSION, outcome="accepted", reviewer="alice")

    def unavailable(request: urllib.request.Request, timeout: int) -> None:
        """Reject the actual read-only broker request.

        Args:
            request: Outgoing status request.
            timeout: HTTP request timeout.

        Raises:
            OSError: If the network fails.
            urllib.error.HTTPError: If broker evidence does not match.
        """
        assert request.full_url == "https://broker/status"
        if failure == "network":
            raise OSError("network unavailable")
        raise urllib.error.HTTPError(
            url=request.full_url,
            code=409,
            msg="Promotion reservation evidence differs",
            hdrs=email.message.Message(),
            fp=None,
        )

    monkeypatch.setenv("VOLUNTEER_PROMOTION_SECRET", "secret")
    monkeypatch.setenv("VOLUNTEER_BROKER_PROMOTION_STATUS_URL", "https://broker/status")
    monkeypatch.setattr(urllib.request, "urlopen", unavailable)
    fresh_reviewer = VolunteerReviewer(store=reviewer.store, results_bucket=RESULTS)
    snapshot = dict(api.files)
    uploads = list(api.uploads)
    assert [summary[0] for summary in fresh_reviewer.list_pending_submissions()] == [
        SUBMISSION
    ]
    with pytest.raises(ReviewError, match="status lookup failed"):
        fresh_reviewer.decide(
            submission_id=SUBMISSION, outcome="accepted", reviewer="bob"
        )
    assert api.files == snapshot
    assert api.uploads == uploads


@pytest.mark.parametrize("corrupt", [False, True])
def test_terminal_recovery_requires_original_predecessor_archives(
    corrupt: bool,
) -> None:
    """Terminal broker state cannot repair missing or corrupt original archives.

    Args:
        corrupt: Whether to corrupt the archive instead of removing it.
    """
    api, reviewer, _ = _reviewer()
    predecessors = _seed_older_results(api=api, reviewer=reviewer)
    inspected = reviewer.show(submission_id=SUBMISSION)
    reviewer.decide(
        submission_id=SUBMISSION,
        outcome="accepted",
        reviewer="alice",
        plan_fingerprint=inspected.plan_fingerprint,
    )
    decision = _decision_content(api)
    digest = hashlib.sha256(decision).hexdigest()
    del api.files[(STAGING, f"volunteer/completions/{SUBMISSION}/{digest}.json")]
    predecessor_digest = hashlib.sha256(next(iter(predecessors.values()))).hexdigest()
    archive_key = (
        STAGING,
        f"volunteer/predecessors/{SUBMISSION}/{predecessor_digest}.json",
    )
    if corrupt:
        api.files[archive_key] = b"corrupted"
    else:
        del api.files[archive_key]
    reviewer.status_checker = lambda issue, submission, outcome, records, digest: (
        "terminal"
    )
    snapshot = dict(api.files)
    uploads = list(api.uploads)
    assert [summary[0] for summary in reviewer.list_pending_submissions()] == [
        SUBMISSION
    ]
    with pytest.raises(ReviewError, match="archive|Archive"):
        reviewer.decide(submission_id=SUBMISSION, outcome="accepted", reviewer="bob")
    assert api.files == snapshot
    assert api.uploads == uploads


@pytest.mark.parametrize("outcome", ["accepted", "rejected"])
def test_terminal_response_loss_recovers_with_durable_digest(
    monkeypatch: pytest.MonkeyPatch, outcome: t.Literal["accepted", "rejected"]
) -> None:
    """Recover lost terminal replies without locks or rewriting newer results.

    Args:
        monkeypatch: Fixture replacing broker transport and configuration.
        outcome: Terminal outcome whose response is lost.
    """
    api, template, _ = _reviewer()
    if outcome == "accepted":
        _seed_older_results(api=api, reviewer=template)
    inspected = template.show(submission_id=SUBMISSION)
    reviewer = VolunteerReviewer(
        store=template.store, results_bucket=RESULTS, publisher=template.publisher
    )
    requests: list[tuple[str, dict[str, object]]] = []
    reservation = {
        "token": "reservation",
        "decision_reviewer": "alice",
        "decision_created_at": "2026-09-06T12:00:00Z",
        "status": "reserved",
    }
    lost_response = True
    bound_digest: str | None = None

    class Response:
        """Fake HTTP response used by the broker request test."""

        def __init__(self, body: dict[str, object]) -> None:
            """Init   for this test.

            Args:
                body:
                    Body supplied to the test.
            """
            self.body = body

        def __enter__(self) -> "Response":
            """Enter the response context.

            Returns:
                This response object.
            """
            return self

        def __exit__(self, *args: object) -> None:
            """Exit the response context without suppressing exceptions.

            Args:
                args:
                    Positional context-manager exit arguments.

            Returns:
                None.
            """
            return None

        def read(self) -> bytes:
            """Serialise the configured response body.

            Returns:
                The response body encoded as JSON bytes.
            """
            return json.dumps(self.body).encode()

    def urlopen(request: urllib.request.Request, timeout: int) -> Response:
        """Urlopen for this test.

        Args:
            request:
                Pytest request for parametrised fixture setup.
            timeout:
                Timeout supplied to the test.

        Returns:
            The value returned by the test helper.

        Raises:
            OSError:
                If the simulated operation fails.
        """
        nonlocal bound_digest, lost_response
        body = json.loads(request.data.decode())
        requests.append((request.full_url, body))
        assert request.unredirected_hdrs["X-promotion-secret"] == "secret"
        if request.full_url.endswith("/status"):
            assert body == {
                "protocol_version": "volunteer-worker/v1",
                "issue_number": 12,
                "submission_id": SUBMISSION,
                "outcome": outcome,
                "records": requests[0][1]["records"],
                "decision_digest": bound_digest,
            }
            return Response(
                {
                    "protocol_version": "volunteer-worker/v1",
                    "status": reservation["status"],
                    "decision_digest": bound_digest,
                }
            )
        if request.full_url.endswith("/reserve"):
            if "reservation_token" not in body:
                if "decision_digest" not in body:
                    return Response(
                        {
                            "status": "reserved",
                            "token": reservation["token"],
                            "decision_reviewer": reservation["decision_reviewer"],
                            "decision_created_at": reservation["decision_created_at"],
                        }
                    )
                assert body["decision_digest"] == bound_digest
                assert reservation["status"] == "terminal"
                return Response(
                    {
                        "status": "terminal",
                        "token": reservation["token"],
                        "decision_reviewer": reservation["decision_reviewer"],
                        "decision_created_at": reservation["decision_created_at"],
                        "decision_digest": decision_digest,
                    }
                )
            assert body["reservation_token"] == reservation["token"]
            bound_digest = body["decision_digest"]
            return Response(
                {
                    "status": reservation["status"],
                    "token": reservation["token"],
                    "decision_digest": bound_digest,
                }
            )
        assert request.full_url.endswith("/promote")
        assert body["reservation_token"] == reservation["token"]
        assert body["decision_digest"] == bound_digest
        reservation["status"] = "terminal"
        if lost_response:
            lost_response = False
            raise OSError("completed response was lost")
        return Response({"status": outcome})

    monkeypatch.setenv("VOLUNTEER_PROMOTION_SECRET", "secret")
    monkeypatch.setenv("VOLUNTEER_BROKER_RESERVATION_URL", "https://broker/reserve")
    monkeypatch.setenv("VOLUNTEER_BROKER_PROMOTION_URL", "https://broker/promote")
    monkeypatch.setenv("VOLUNTEER_BROKER_PROMOTION_STATUS_URL", "https://broker/status")
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)

    with pytest.raises(OSError, match="response was lost"):
        reviewer.decide(
            submission_id=SUBMISSION,
            outcome=outcome,
            reviewer="alice",
            plan_fingerprint=inspected.plan_fingerprint,
        )
    decision = _decision_content(api)
    decision_digest = hashlib.sha256(decision).hexdigest()
    assert bound_digest == decision_digest
    initial_uploads = list(api.uploads)
    if outcome == "accepted":
        record = inspected.records[0]
        successor = json.loads(record.content)
        successor["eval_library"]["version"] = "19.0.0"
        api.files[(RESULTS, record.canonical_path)] = json.dumps(successor).encode()
    canonical = {key: value for key, value in api.files.items() if key[0] == RESULTS}

    # The fresh process has no publication adapter or publication credentials.
    monkeypatch.delenv("CANONICAL_PUBLICATION_SECRET", raising=False)
    monkeypatch.delenv("CANONICAL_PUBLICATION_URL", raising=False)
    fresh_reviewer = VolunteerReviewer(store=template.store, results_bucket=RESULTS)
    assert fresh_reviewer.list_pending_submissions() == []
    assert api.uploads == initial_uploads
    fresh_reviewer.decide(submission_id=SUBMISSION, outcome=outcome, reviewer="bob")
    receipt_path = f"volunteer/completions/{SUBMISSION}/{decision_digest}.json"
    assert api.uploads == [*initial_uploads, (STAGING, receipt_path)]
    assert _decision_content(api) == decision
    assert {
        key: value for key, value in api.files.items() if key[0] == RESULTS
    } == canonical

    reserve_requests = [
        body
        for url, body in requests
        if url.endswith("/reserve") and "reservation_token" not in body
    ]
    assert len(reserve_requests) == 1
    assert "decision_digest" not in reserve_requests[0]
    assert len([body for url, body in requests if url.endswith("/promote")]) == 1
    assert len([body for url, body in requests if url.endswith("/status")]) == 2

    # A receipted replay no longer even needs broker credentials or transport.
    monkeypatch.delenv("VOLUNTEER_PROMOTION_SECRET")
    request_count = len(requests)
    uploads = list(api.uploads)
    fresh_reviewer.decide(submission_id=SUBMISSION, outcome=outcome, reviewer="carol")
    assert fresh_reviewer.list_pending_submissions() == []
    assert len(requests) == request_count
    assert api.uploads == uploads


def test_unattested_manifest_is_accepted_with_its_provenance() -> None:
    """A run without an attested image passes review and keeps that provenance."""
    api, reviewer, broker_calls = _reviewer()
    manifest = _manifest(api=api)
    manifest["image_digest"] = "unattested"
    _store_manifest(api=api, manifest=manifest)

    report = reviewer.show(SUBMISSION)
    assert report.provenance["image_digest"] == "unattested"
    reviewer.decide(SUBMISSION, "accepted", "maintainer")

    assert broker_calls == [(12, SUBMISSION, "accepted")]
    assert [key for key in api.files if key[0] == RESULTS]
