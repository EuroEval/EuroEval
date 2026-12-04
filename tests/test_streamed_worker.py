"""Integration tests for streamed worker evaluation and restart recovery."""

import dataclasses
import typing as t
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

from euroeval_worker import runtime
from euroeval_worker.broker import BrokerProtocol
from euroeval_worker.state import StateStore
from euroeval_worker.types import Claim, EEERecord, ExpectedScope, Lease
from tests.test_euroeval_worker import HARDWARE, LEASE


def test_worker_resumes_partial_streamed_evaluation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Resume a streamed evaluation without repeating acknowledged work.

    Args:
        monkeypatch: Fixture replacing authentication and safety checks.
        tmp_path: Directory used for durable worker state.
    """
    monkeypatch.setattr(
        runtime, "authenticate", lambda client, state: ("cred", "login")
    )
    monkeypatch.setattr(
        runtime, "check_model_safety", lambda lease, gpus, free_disk_bytes=None: None
    )
    suffixes = ('["dataset",false,false]', '["dataset",false,true]')
    scope = ExpectedScope(
        policy_version="test-policy",
        language_group="da",
        allowed_identity_suffix_sets=(suffixes,),
        count=2,
        warnings=(),
        task_groups=("sequence_classification",),
    )
    lease = dataclasses.replace(LEASE, expected_scope=scope)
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
            on_plan: Callable[[Sequence[str]], None] | None = None,
            on_result: Callable[[EEERecord], None] | None = None,
            completed_identities: Sequence[str] = (),
        ) -> list[EEERecord]:
            """Stream the remaining result, failing once after a durable prefix.

            Args:
                lease: Lease being evaluated.
                output_path: Worker output path.
                on_plan: Callback for the complete evaluation plan.
                on_result: Callback for each completed result.
                completed_identities: Identities already completed in durable state.

            Returns:
                Remaining emitted records.

            Raises:
                SystemExit: Simulated process exit after persisting the first result.
            """
            del lease, output_path
            self.completed.append(tuple(completed_identities))
            assert callable(on_plan)
            assert callable(on_result)
            on_plan(suffixes)
            self.attempt += 1
            if self.attempt == 1:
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

        def claim(self, credential: str, hardware: object) -> Claim:
            """Return the same lease initially and after process restart."""
            del credential, hardware
            self.claims += 1
            return Claim(lease=lease)

        def finalise(self, credential: str, lease_id: str) -> str:
            """Accept lease completion.

            Returns:
                Stable submission identifier.
            """
            del credential, lease_id
            self.finalised += 1
            return "submission"

        def heartbeat(self, credential: str, lease_id: str) -> str:
            """Provide a valid heartbeat expiry.

            Returns:
                Lease expiry timestamp.
            """
            del credential, lease_id
            return lease.expires_at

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
    assert len(active.records) == 1
    assert active.records[0].acknowledged is True
    first_digest = active.records[0].digest
    assert broker.submitted == [first_digest]

    runtime.Worker(
        client=t.cast(BrokerProtocol, broker),
        state=StateStore(tmp_path),
        evaluator=evaluator,
        hardware_factory=lambda: HARDWARE,
    ).run(once=True)

    assert evaluator.completed[1] == (suffixes[0],)
    assert broker.submitted == [results[0].digest, results[1].digest]
    assert broker.finalised == 1
    assert StateStore(tmp_path).load_active() is None
