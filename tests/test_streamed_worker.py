"""Integration tests for streamed worker evaluation and restart recovery."""

import dataclasses
import typing as t
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

from euroeval.data_models import ResultIdentity
from euroeval_worker import runtime
from euroeval_worker.broker import BrokerError, BrokerProtocol, PlanAlreadyCovered
from euroeval_worker.state import PendingRecord, StateStore
from euroeval_worker.types import (
    Claim,
    EEERecord,
    HardwareReport,
    InvalidBenchmarkOutcome,
    Lease,
)
from tests.test_euroeval_worker import HARDWARE, LEASE, Broker


@pytest.mark.parametrize("managed", [False, True])
def test_exhausted_upload_preserves_durable_results(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, managed: bool
) -> None:
    """Retry durable results after an outage without losing ownership or output.

    Args:
        monkeypatch: Replaces authentication and retry delays.
        tmp_path: Private restart directory.
        managed: Whether the launcher manages the worker process.
    """
    monkeypatch.setattr(
        runtime, "authenticate", lambda client, state: ("cred", "login")
    )
    monkeypatch.setattr(runtime.time, "sleep", lambda seconds: None)
    state = StateStore(directory=tmp_path)
    state.save_auth(credential="cred", github_login="login")
    records = tuple(
        PendingRecord.from_record(record=EEERecord({"id": index})) for index in (1, 2)
    )
    plan = ('["dataset",false,false]', '["dataset",false,true]')
    state.save_active(
        lease=LEASE,
        records=records,
        github_login="login",
        managed_image_digest=LEASE.image_digest if managed else None,
        evaluation_complete=True,
    )
    state.save_plan(plan)

    class OutageBroker(Broker):
        """Reject the second upload until its bounded retries are exhausted."""

        def __init__(self) -> None:
            """Track accepted and attempted immutable uploads."""
            super().__init__()
            self.attempts: list[tuple[str, str]] = []
            self.available = False

        def submit_result(
            self, credential: str, lease: Lease, result: EEERecord
        ) -> None:
            """Keep exact upload bytes across retries and recovery.

            Args:
                credential: Active authentication credential.
                lease: Owned lease.
                result: Durable immutable result.

            Raises:
                BrokerError: While the second result cannot be uploaded.
            """
            self.attempts.append((result.record_json, result.digest))
            if result.digest == records[1].digest and not self.available:
                raise BrokerError("bucket unavailable", status=502)

    class NoEvaluation:
        """Reject regeneration of already completed evaluation output."""

        def evaluate(self, lease: Lease, output_path: Path) -> list[EEERecord]:
            """Fail if durable evaluation is repeated.

            Args:
                lease: Owned lease.
                output_path: Evaluation output path.

            Raises:
                AssertionError: Always, because evaluation is complete.
            """
            raise AssertionError("durable evaluation was repeated")

    broker = OutageBroker()

    def hardware() -> HardwareReport:
        """Make the managed retry loop inspect the checkpoint after the outage.

        Returns:
            The worker hardware report.
        """
        if managed and len(broker.attempts) >= 4:
            active = StateStore(directory=tmp_path).load_active()
            assert active is not None
            assert active.applicable_identity_suffixes == plan
            assert active.records[0].acknowledged
            assert not active.records[1].acknowledged
            assert broker.releases == []
            broker.available = True
        return HARDWARE

    worker = runtime.Worker(
        client=broker,
        state=state,
        evaluator=NoEvaluation(),
        hardware_factory=hardware,
        image_digest=LEASE.image_digest if managed else None,
    )
    if managed:
        assert worker.run(launcher_managed=True) == 0
    else:
        with pytest.raises(BrokerError, match="bucket unavailable"):
            worker.run(once=True)
        active = StateStore(directory=tmp_path).load_active()
        assert active is not None
        assert active.applicable_identity_suffixes == plan
        assert active.records[0].acknowledged
        assert not active.records[1].acknowledged
        assert [(record.record_json, record.digest) for record in active.records] == [
            (record.record_json, record.digest) for record in records
        ]
        assert broker.releases == []
        broker.available = True
        runtime.Worker(
            client=broker,
            state=StateStore(directory=tmp_path),
            evaluator=NoEvaluation(),
            hardware_factory=lambda: HARDWARE,
        ).run(once=True)
    first_upload = (records[0].record_json, records[0].digest)
    remaining_upload = (records[1].record_json, records[1].digest)
    assert broker.attempts.count(first_upload) == 1
    assert len(broker.attempts) > 2
    assert all(upload == remaining_upload for upload in broker.attempts[1:])
    assert broker.releases == []
    assert broker.finalised
    assert StateStore(directory=tmp_path).load_active() is None


def test_invalid_checkpoint_failure_is_not_an_evaluation_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Keep persistence failures out of the whole-lease evaluation retry policy.

    Args:
        monkeypatch: Replaces authentication, registration and safety preflight.
        tmp_path: Durable restart directory.
    """
    monkeypatch.setattr(
        runtime, "authenticate", lambda client, state: ("cred", "login")
    )
    monkeypatch.setattr(
        runtime, "check_model_safety", lambda lease, gpus, free_disk_bytes=None: None
    )
    suffix = '["test",false,true]'
    failure = OSError("checkpoint unavailable")

    class UnwritableState(StateStore):
        """Fail only the invalid-outcome checkpoint, not initial lease persistence."""

        def add_invalid_benchmark(self, outcome: InvalidBenchmarkOutcome) -> None:
            """Reject an invalid checkpoint with its original persistence failure.

            Args:
                outcome: Invalid outcome to checkpoint.
            """
            raise failure

    class InvalidEvaluator:
        """Register a plan and report one invalid benchmark."""

        def evaluate(
            self,
            lease: Lease,
            output_path: Path,
            *,
            on_plan: Callable[[Sequence[str]], Sequence[ResultIdentity]],
            on_result: Callable[[EEERecord], None],
            completed_identities: set[str],
            on_invalid_benchmark: Callable[[InvalidBenchmarkOutcome], None],
        ) -> list[EEERecord]:
            """Report an invalid outcome only after the plan is registered.

            Args:
                lease: Owned lease.
                output_path: Evaluation output path.
                on_plan: Plan registration callback.
                on_result: Scored result callback.
                completed_identities: Durable previous identities.
                on_invalid_benchmark: Invalid outcome checkpoint callback.

            Returns:
                No scored records.
            """
            on_plan((suffix,))
            on_invalid_benchmark(
                InvalidBenchmarkOutcome(
                    identity_suffix=suffix, reason="Unsupported task"
                )
            )
            return []

    broker = Broker()
    monkeypatch.setattr(
        broker,
        "register_plan",
        lambda credential, lease_id, applicable_identity_suffixes: (),
        raising=False,
    )
    worker = runtime.Worker(
        client=broker,
        state=UnwritableState(directory=tmp_path),
        evaluator=InvalidEvaluator(),
        hardware_factory=lambda: HARDWARE,
    )
    with pytest.raises(OSError) as caught:
        worker.run(once=True)
    assert caught.value is failure
    active = StateStore(directory=tmp_path).load_active()
    assert active is not None
    assert active.invalid_benchmarks == ()
    assert active.evaluation_failures == 0
    assert not active.evaluation_complete
    assert not active.release_pending
    assert broker.releases == []
    assert not broker.finalised


@pytest.mark.parametrize("evaluation_complete", [False, True])
def test_invalid_checkpoint_rejects_incompatible_adapters(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, evaluation_complete: bool
) -> None:
    """Never regenerate or silently omit invalid claims with older adapters.

    Args:
        monkeypatch: Replaces authentication and safety preflight.
        tmp_path: Durable restart directory.
        evaluation_complete: Whether only finalisation remains on restart.
    """
    monkeypatch.setattr(
        runtime, "authenticate", lambda client, state: ("cred", "login")
    )
    monkeypatch.setattr(
        runtime, "check_model_safety", lambda lease, gpus, free_disk_bytes=None: None
    )
    suffix = '["test",false,true]'
    outcome = InvalidBenchmarkOutcome(identity_suffix=suffix, reason="Unsupported task")
    state = StateStore(directory=tmp_path)
    state.save_active(
        lease=LEASE,
        github_login="login",
        applicable_identity_suffixes=(suffix,),
        invalid_benchmarks=(outcome,),
        evaluation_complete=evaluation_complete,
    )

    class LegacyEvaluator:
        """Expose the old evaluator interface without invalid-outcome support."""

        def evaluate(self, lease: Lease, output_path: Path) -> list[EEERecord]:
            """Reject any attempt to regenerate saved invalid outcomes.

            Args:
                lease: Owned lease.
                output_path: Evaluation output path.

            Raises:
                AssertionError: Always, because the adapter is incompatible.
            """
            raise AssertionError("incompatible evaluator was called")

    broker = Broker()
    worker = runtime.Worker(
        client=broker,
        state=state,
        evaluator=LegacyEvaluator(),
        hardware_factory=lambda: HARDWARE,
    )
    with pytest.raises(RuntimeError, match="persisted invalid benchmarks"):
        worker.run(once=True)
    assert not broker.finalised
    assert broker.submissions == 0


@pytest.mark.parametrize("already_covered", [True, False])
def test_registration_outcome_does_not_become_evaluation_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, already_covered: bool
) -> None:
    """Covered plans release normally; broker failures retain their error type.

    Args:
        monkeypatch: Fixture replacing authentication and hardware safety.
        tmp_path: Isolated restart directory.
        already_covered: Whether registration found complete canonical coverage.
    """
    monkeypatch.setattr(
        runtime, "authenticate", lambda client, state: ("cred", "login")
    )
    monkeypatch.setattr(
        runtime, "check_model_safety", lambda lease, gpus, free_disk_bytes=None: None
    )
    plan = ('["dataset",false,false]',)

    class PlanBroker(Broker):
        """Expose the broker's terminal registration outcome."""

        def register_plan(
            self,
            credential: str,
            lease_id: str,
            applicable_identity_suffixes: tuple[str, ...],
        ) -> tuple[str, ...]:
            """Respond without starting model evaluation.

            Args:
                credential: Worker credential.
                lease_id: Active lease.
                applicable_identity_suffixes: Runtime plan.

            Raises:
                PlanAlreadyCovered: Complete canonical coverage.
                BrokerError: Non-evaluation registration failure.
            """
            assert applicable_identity_suffixes == plan
            if already_covered:
                raise PlanAlreadyCovered("already covered")
            raise BrokerError("registration unavailable", status=503)

    class PlanEvaluator:
        """Register a plan before producing any evaluation results."""

        def evaluate(
            self,
            lease: Lease,
            output_path: Path,
            *,
            on_plan: Callable[[Sequence[str]], Sequence[ResultIdentity]],
            on_result: Callable[[EEERecord], None],
            completed_identities: set[str],
        ) -> list[EEERecord]:
            """Stop at the registration outcome.

            Args:
                lease: Active lease.
                output_path: Isolated output path.
                on_plan: Runtime registration callback.
                on_result: Runtime result callback.
                completed_identities: Durable previous results.

            Raises:
                AssertionError: If registration unexpectedly returns.
            """
            on_plan(plan)
            raise AssertionError("registration must stop evaluation")

    broker = PlanBroker()
    state = StateStore(tmp_path)
    worker = runtime.Worker(
        client=t.cast(BrokerProtocol, broker),
        state=state,
        evaluator=t.cast(runtime.Evaluator, PlanEvaluator()),
        hardware_factory=lambda: HARDWARE,
    )
    if already_covered:
        worker.run(once=True)
        assert broker.releases == ["already_covered"]
    else:
        with pytest.raises(BrokerError, match="registration unavailable"):
            worker.run(once=True)
        assert broker.releases == []
        assert worker.state.load_active() is not None
    assert broker.submissions == 0
    assert not broker.finalised
    assert (state.load_active() is not None) is (not already_covered)


@pytest.mark.parametrize("invalid", [False, True])
def test_worker_resumes_partial_streamed_evaluation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, invalid: bool
) -> None:
    """Resume a streamed evaluation without repeating acknowledged work.

    Args:
        monkeypatch: Fixture replacing authentication and safety checks.
        tmp_path: Directory used for durable worker state.
        invalid: Whether the first identity has an invalid outcome rather than a score.
    """
    monkeypatch.setattr(
        runtime, "authenticate", lambda client, state: ("cred", "login")
    )
    monkeypatch.setattr(
        runtime, "check_model_safety", lambda lease, gpus, free_disk_bytes=None: None
    )
    suffixes = (
        '["dataset",false,false]',
        '["dataset",false,true]',
        '["covered-dataset",false,false]',
    )
    lease = dataclasses.replace(LEASE, expected_scope=None)
    outcome = InvalidBenchmarkOutcome(
        identity_suffix=suffixes[0], reason="Unsupported task"
    )
    results = tuple(
        EEERecord(
            {
                "schema_version": "0.3.0",
                "model_info": {"id": lease.model_id},
                "eval_library": {
                    "name": "euroeval",
                    "version": lease.euroeval_version,
                    "additional_details": {
                        "dataset": "dataset",
                        "validation_split": False,
                        "few_shot": shot,
                    },
                },
                "evaluation_results": [
                    {"evaluation_name": "accuracy", "score_details": {"score": 0.5}}
                ],
            }
        )
        for shot in (False, True)
    )

    class StreamedEvaluator:
        """Emit ordinary results incrementally and expose resume support."""

        def __init__(self) -> None:
            self.attempt = 0
            self.completed: list[tuple[str, ...]] = []

        def evaluate(
            self,
            lease: Lease,
            output_path: Path,
            *,
            on_plan: Callable[[Sequence[str]], Sequence[ResultIdentity]] | None = None,
            on_result: Callable[[EEERecord], None] | None = None,
            completed_identities: Sequence[str] = (),
            on_invalid_benchmark: Callable[[InvalidBenchmarkOutcome], None]
            | None = None,
        ) -> list[EEERecord]:
            """Stream the remaining result, failing once after a durable prefix.

            Args:
                lease: Lease being evaluated.
                output_path: Worker output path.
                on_plan: Callback for the complete evaluation plan.
                on_result: Callback for each completed result.
                completed_identities: Identities already completed in durable state.
                on_invalid_benchmark: Callback for an invalid identity in the plan.

            Returns:
                Remaining emitted records.

            Raises:
                SystemExit: Simulated process exit after persisting the first result.
            """
            del lease, output_path
            self.completed.append(tuple(completed_identities))
            assert callable(on_plan)
            assert callable(on_result)
            assert on_plan(suffixes) == [
                ResultIdentity(
                    model=LEASE.model_id,
                    dataset="covered-dataset",
                    validation_split=False,
                    few_shot=False,
                )
            ]
            self.attempt += 1
            if self.attempt == 1:
                if invalid:
                    assert callable(on_invalid_benchmark)
                    on_invalid_benchmark(outcome)
                else:
                    on_result(results[0])
                raise SystemExit("interrupted stream")
            assert suffixes[0] in completed_identities
            assert suffixes[1] not in completed_identities
            on_result(results[1])
            return [results[1]]

    class StreamBroker:
        """Record public broker effects for one resumable lease."""

        def __init__(self) -> None:
            self.submitted: list[str] = []
            self.finalised = 0
            self.claims = 0
            self.plans: list[tuple[str, ...]] = []
            self.invalid_claims: list[tuple[InvalidBenchmarkOutcome, ...]] = []

        def claim(self, credential: str, hardware: object) -> Claim:
            """Return the same lease initially and after process restart."""
            del credential, hardware
            self.claims += 1
            return Claim(lease=lease)

        def finalise(
            self,
            credential: str,
            lease_id: str,
            *,
            invalid_benchmarks: tuple[InvalidBenchmarkOutcome, ...] = (),
        ) -> str:
            """Accept persisted claims, with one retryable outage for invalid claims.

            Args:
                credential: Active credential.
                lease_id: Owned lease.
                invalid_benchmarks: Durable failure claims, separate from scores.

            Returns:
                Stable submission identifier.

            Raises:
                BrokerError: Once, to exercise completed-evaluation restart recovery.
            """
            del credential, lease_id
            self.finalised += 1
            self.invalid_claims.append(invalid_benchmarks)
            if invalid and self.finalised == 1:
                raise BrokerError("finalisation unavailable", status=503)
            return "submission"

        def heartbeat(self, credential: str, lease_id: str) -> str:
            """Provide a valid heartbeat expiry.

            Returns:
                Lease expiry timestamp.
            """
            del credential, lease_id
            return lease.expires_at

        def register_plan(
            self,
            credential: str,
            lease_id: str,
            applicable_identity_suffixes: tuple[str, ...],
        ) -> tuple[str, ...]:
            """Accept an immutable plan, including repeat registration on restart.

            Args:
                credential: Worker credential.
                lease_id: Active lease.
                applicable_identity_suffixes: Full runtime plan.

            Returns:
                Canonical coverage for the separate covered dataset.
            """
            del credential, lease_id
            self.plans.append(applicable_identity_suffixes)
            return (suffixes[2],)

        def submit_result(
            self, credential: str, lease: Lease, result: EEERecord
        ) -> None:
            """Record each broker-accepted result."""
            del credential, lease
            self.submitted.append(result.digest)

    broker = StreamBroker()
    evaluator = StreamedEvaluator()
    state = StateStore(tmp_path)
    first_worker = runtime.Worker(
        client=t.cast(BrokerProtocol, broker),
        state=state,
        evaluator=evaluator,
        hardware_factory=lambda: HARDWARE,
    )
    with pytest.raises(SystemExit, match="interrupted stream"):
        first_worker.run(once=True)

    active = state.load_active()
    assert active is not None
    assert active.evaluation_complete is False
    expected_invalid = (outcome,) if invalid else ()
    assert active.invalid_benchmarks == expected_invalid
    assert len(active.records) == (0 if invalid else 1)
    assert all(record.acknowledged for record in active.records)
    expected_uploads = [] if invalid else [results[0].digest]
    assert broker.submitted == expected_uploads
    state.renew_active(
        lease=dataclasses.replace(lease, expires_at="2099-01-02T00:00:00Z")
    )
    renewed = StateStore(tmp_path).load_active()
    assert renewed is not None
    assert renewed.invalid_benchmarks == expected_invalid

    resumed = runtime.Worker(
        client=t.cast(BrokerProtocol, broker),
        state=StateStore(tmp_path),
        evaluator=evaluator,
        hardware_factory=lambda: HARDWARE,
    )
    if invalid:
        with pytest.raises(BrokerError, match="finalisation unavailable"):
            resumed.run(once=True)
        checkpoint = StateStore(tmp_path).load_active()
        assert checkpoint is not None
        assert checkpoint.evaluation_complete
        assert checkpoint.invalid_benchmarks == expected_invalid
        assert not checkpoint.release_pending
        runtime.Worker(
            client=t.cast(BrokerProtocol, broker),
            state=StateStore(tmp_path),
            evaluator=evaluator,
            hardware_factory=lambda: HARDWARE,
        ).run(once=True)
    else:
        resumed.run(once=True)

    assert evaluator.attempt == 2
    assert evaluator.completed[1] == (suffixes[0],)
    assert broker.submitted == [*expected_uploads, results[1].digest]
    assert broker.finalised == (2 if invalid else 1)
    assert all(claims == expected_invalid for claims in broker.invalid_claims)
    assert broker.plans == [suffixes, suffixes]
    assert StateStore(tmp_path).load_active() is None
