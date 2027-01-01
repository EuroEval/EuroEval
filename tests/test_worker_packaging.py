"""Worker entry points must work without the unpackaged leaderboard modules."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from euroeval_worker.types import EEERecord, JsonObject


@pytest.mark.parametrize(
    ("split", "shot", "expected"),
    [
        (False, True, '["test",false,true]'),
        ("FaLsE", "TRUE", '["test",false,true]'),
        (None, "NoNe", '["test",null,null]'),
    ],
)
def test_record_identity_normalises_eee_flags(
    split: bool | str | None, shot: bool | str | None, expected: str
) -> None:
    """Use EEE metadata to produce the same identity across flag representations."""
    record = EEERecord(
        record={
            "dataset": "not-the-eee-dataset",
            "model_info": {"name": "org/model"},
            "eval_library": {
                "additional_details": {
                    "dataset": "test",
                    "validation_split": split,
                    "few_shot": shot,
                }
            },
        }
    )
    assert record.identity_suffix == expected


@pytest.mark.parametrize(
    "record",
    [
        {},
        {"model_info": {"id": "org/model"}, "eval_library": []},
        {"model_info": {"id": "org/model"}, "eval_library": {"additional_details": []}},
        *[
            {
                "model_info": {"id": "org/model"},
                "eval_library": {
                    "additional_details": {"dataset": dataset, "few_shot": flag}
                },
            }
            for dataset, flag in [
                ("test", 1),
                ("test", "yes"),
                ("test", " true"),
                ([], True),
                ("", True),
            ]
        ],
    ],
)
def test_record_identity_rejects_malformed_metadata(record: JsonObject) -> None:
    """Malformed results must not become completed runtime identities."""
    with pytest.raises(ValueError):
        _ = EEERecord(record=record).identity_suffix


@pytest.mark.parametrize("entry_point", ["inspect-state", "runtime"])
def test_worker_entry_points_without_leaderboards(
    tmp_path: Path, entry_point: str
) -> None:
    """Inspect state and load evaluation orchestration in a worker-only install."""
    script = '''
import importlib.abc
import json
import sys

class BlockLeaderboards(importlib.abc.MetaPathFinder):
    """Model the leaderboard package being absent from the worker wheel."""

    def find_spec(self, fullname, path=None, target=None):
        """Reject imports unavailable in the distributed worker."""
        if fullname == "leaderboards" or fullname.startswith("leaderboards."):
            raise ModuleNotFoundError("leaderboards is not packaged with the worker")
        return None

sys.meta_path.insert(0, BlockLeaderboards())
if sys.argv[1] == "inspect-state":
    from euroeval_worker.cli import main
    raise SystemExit(main(["--inspect-state", "--state-dir", sys.argv[2]]))
else:
    from euroeval_worker.runtime import Worker
    print(json.dumps({"runtime_loaded": True}))
'''
    result = subprocess.run(
        [sys.executable, "-c", script, entry_point, str(tmp_path / "state")],
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
        },
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    if entry_point == "inspect-state":
        assert payload["active"] is False
        assert not (tmp_path / "state").exists()
    else:
        assert payload["runtime_loaded"] is True
