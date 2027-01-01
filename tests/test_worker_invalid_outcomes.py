"""Public worker adapter contracts for explicit invalid benchmark outcomes."""

import dataclasses
import json
import typing as t
from collections.abc import Callable
from pathlib import Path

import pytest

from euroeval.data_models import ResultIdentity
from euroeval.exceptions import InvalidBenchmark
from euroeval_worker import evaluator
from euroeval_worker.broker import BrokerClient
from euroeval_worker.state import PendingRecord, StateStore
from euroeval_worker.types import CanaryInstruction, EEERecord, InvalidBenchmarkOutcome
from tests.test_euroeval_worker import LEASE

SUFFIX = '["test",false,true]'
OUTCOME = InvalidBenchmarkOutcome(identity_suffix=SUFFIX, reason="Unsupported task")


def test_evaluator_reports_bounded_invalid_outcomes_but_not_canaries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Adapt ordinary failures while canary failure still aborts evaluation.

    Args:
        monkeypatch:
            Replaces the expensive benchmarker with its callback contract.
        tmp_path:
            Isolated output and cache directory.
    """
    identity = ResultIdentity(
        model=LEASE.model_id, dataset="test", validation_split=False, few_shot=True
    )

    class Benchmarker:
        """Emit one ordinary failure, then a fatal canary failure."""

        def __init__(self, **kwargs: object) -> None:
            """Accept benchmark configuration.

            Args:
                kwargs:
                    Evaluation configuration.
            """

        def benchmark(self, **kwargs: object) -> list[object]:
            """Exercise the two distinct failure contracts.

            Args:
                kwargs:
                    Dataset selection and optional callbacks.

            Returns:
                No scored records for the ordinary evaluation.

            Raises:
                InvalidBenchmark:
                    If this is the canary evaluation.
            """
            if kwargs["task"] == ["contamination-detection"]:
                assert "on_invalid_benchmark" not in kwargs
                raise InvalidBenchmark(message="Canary failed")
            callback = kwargs["on_invalid_benchmark"]
            assert callable(callback)
            t.cast(Callable[[ResultIdentity, InvalidBenchmark], None], callback)(
                identity, InvalidBenchmark(message="x" * 600)
            )
            return []

    monkeypatch.setattr(evaluator, "Benchmarker", Benchmarker)
    outcomes: list[InvalidBenchmarkOutcome] = []
    lease = dataclasses.replace(
        LEASE,
        contamination_canary=CanaryInstruction(
            status="required",
            protocol_version="v1",
            corpus_revision="r",
            corpus_sha256="h",
        ),
    )
    with pytest.raises(InvalidBenchmark, match="Canary failed"):
        evaluator.EuroEvalEvaluator(cache_dir=tmp_path).evaluate(
            lease=lease,
            output_path=tmp_path / "output.jsonl",
            on_invalid_benchmark=outcomes.append,
        )
    assert outcomes == [
        InvalidBenchmarkOutcome(identity_suffix=SUFFIX, reason="x" * 512)
    ]


@pytest.mark.parametrize("outcomes", [(), (OUTCOME,)])
def test_finalise_sends_only_nonempty_invalid_outcomes(
    outcomes: tuple[InvalidBenchmarkOutcome, ...],
) -> None:
    """Report failure claims without changing the legacy empty request shape.

    Args:
        outcomes:
            Optional failure claims to submit.
    """
    payloads: list[dict[str, object]] = []

    def request(
        method: str,
        url: str,
        headers: dict[str, str],
        payload: dict[str, object] | None,
    ) -> dict[str, object]:
        """Capture the broker request and return a finalisation receipt.

        Args:
            method:
                HTTP method.
            url:
                Broker endpoint.
            headers:
                Authentication and content headers.
            payload:
                Finalisation request body.

        Returns:
            A valid broker finalisation response.
        """
        assert payload is not None
        payloads.append(payload)
        return {
            "protocol_version": "volunteer-worker/v1",
            "submission_id": "submission",
        }

    client = BrokerClient(server="https://broker.test", request=request)
    assert (
        client.finalise(
            credential="credential",
            lease_id=LEASE.lease_id,
            invalid_benchmarks=outcomes,
        )
        == "submission"
    )
    if outcomes:
        assert payloads[0]["invalid_benchmarks"] == [OUTCOME.to_dict()]
    else:
        assert "invalid_benchmarks" not in payloads[0]


@pytest.mark.parametrize(
    "outcome",
    [
        OUTCOME,
        dataclasses.replace(OUTCOME, reason="Conflicting diagnostic"),
        dataclasses.replace(OUTCOME, identity_suffix='["unplanned",false,true]'),
        dataclasses.replace(
            OUTCOME, identity_suffix='["contamination-detection",false,true]'
        ),
        dataclasses.replace(OUTCOME, reason="x" * 513),
        dataclasses.replace(OUTCOME, reason=" "),
    ],
)
def test_invalid_outcome_rejection_keeps_checkpoint(
    tmp_path: Path, outcome: InvalidBenchmarkOutcome
) -> None:
    """Reject duplicate, conflicting and malformed claims without changing state.

    Args:
        tmp_path:
            Private state directory.
        outcome:
            Invalid addition to an existing checkpoint.
    """
    state = StateStore(directory=tmp_path)
    state.save_active(lease=LEASE)
    state.save_plan(applicable_identity_suffixes=(SUFFIX,))
    state.add_invalid_benchmark(outcome=OUTCOME)
    with pytest.raises(ValueError):
        state.add_invalid_benchmark(outcome=outcome)
    active = state.load_active()
    assert active is not None
    assert active.invalid_benchmarks == (OUTCOME,)


def test_invalid_outcome_requires_frozen_plan(tmp_path: Path) -> None:
    """Reject claims before registration and reject corrupt persisted accounting.

    Args:
        tmp_path:
            Private state directory.
    """
    state = StateStore(directory=tmp_path)
    state.save_active(lease=LEASE)
    with pytest.raises(ValueError):
        state.add_invalid_benchmark(outcome=OUTCOME)
    persisted = json.loads(state.active_path.read_text())
    persisted.pop("invalid_benchmarks")
    state.active_path.write_text(json.dumps(persisted))
    active = state.load_active()
    assert active is not None
    assert active.invalid_benchmarks == ()
    persisted["invalid_benchmarks"] = [OUTCOME.to_dict()]
    state.active_path.write_text(json.dumps(persisted))
    with pytest.raises(RuntimeError, match="invalid active worker state"):
        state.load_active()


def test_invalid_outcome_survives_state_updates(tmp_path: Path) -> None:
    """Keep checkpointed failure claims through restart and lease bookkeeping.

    Args:
        tmp_path:
            Private state directory.
    """
    state = StateStore(directory=tmp_path)
    state.save_active(lease=LEASE, github_login="volunteer")
    state.save_plan(applicable_identity_suffixes=(SUFFIX,))
    state.add_invalid_benchmark(outcome=OUTCOME)
    state = StateStore(directory=tmp_path)
    state.renew_active(
        lease=dataclasses.replace(LEASE, expires_at="2100-01-01T00:00:00Z")
    )
    state.save_records(records=())
    state.mark_evaluation_complete()
    state.record_evaluation_failure(lease_id=LEASE.lease_id, max_failures=3)
    state.mark_release_pending(lease_id=LEASE.lease_id, github_login="volunteer")
    state.mark_finalised(submission_id="submission")
    active = StateStore(directory=tmp_path).load_active()
    assert active is not None
    assert active.invalid_benchmarks == (OUTCOME,)
    assert active.evaluation_complete
    assert active.applicable_identity_suffixes == (SUFFIX,)
    assert active.lease.expires_at == "2100-01-01T00:00:00Z"


@pytest.mark.parametrize("invalid_first", [False, True])
@pytest.mark.parametrize("string_flags", [False, True])
def test_scored_and_invalid_outcomes_cannot_overlap(
    tmp_path: Path, invalid_first: bool, string_flags: bool
) -> None:
    """Disallow contradictory accounting regardless of checkpoint order.

    Args:
        tmp_path:
            Private state directory.
        invalid_first:
            Whether the invalid claim precedes the scored result.
        string_flags:
            Whether EEE flags use their emitted string representation.
    """
    record = EEERecord(
        record={
            "model_info": {"id": LEASE.model_id},
            "eval_library": {
                "additional_details": {
                    "dataset": "test",
                    "validation_split": "FaLsE" if string_flags else False,
                    "few_shot": "TrUe" if string_flags else True,
                }
            },
        }
    )
    state = StateStore(directory=tmp_path)
    state.save_active(lease=LEASE)
    state.save_plan(applicable_identity_suffixes=(SUFFIX,))
    if invalid_first:
        state.add_invalid_benchmark(outcome=OUTCOME)
        with pytest.raises(ValueError):
            state.add_record(record=record)
        with pytest.raises(ValueError):
            state.save_records(records=(PendingRecord.from_record(record=record),))
    else:
        state.add_record(record=record)
        with pytest.raises(ValueError):
            state.add_invalid_benchmark(outcome=OUTCOME)
    active = state.load_active()
    assert active is not None
    assert bool(active.invalid_benchmarks) is invalid_first
    assert bool(active.records) is not invalid_first
