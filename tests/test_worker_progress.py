"""Public-interface tests for durable worker evaluation progress."""

from pathlib import Path

from euroeval_worker.state import StateStore
from euroeval_worker.types import EEERecord
from tests.test_euroeval_worker import LEASE


def test_record_persistence_preserves_evaluation_plan_and_completion(
    tmp_path: Path,
) -> None:
    """Saving streamed records does not erase the planned identity checkpoint."""
    state = StateStore(tmp_path)
    state.save_active(LEASE)
    state.save_plan(("dataset-a__validation__zero", "dataset-a__validation__two"))
    state.mark_evaluation_complete()

    state.add_record(EEERecord({"dataset": "dataset-a"}))

    active = state.load_active()
    assert active is not None
    assert active.applicable_identity_suffixes == (
        "dataset-a__validation__zero",
        "dataset-a__validation__two",
    )
    assert active.evaluation_complete
    assert len(active.records) == 1
