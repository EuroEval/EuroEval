"""Public few-shot extraction behavior for text-length heuristics."""

import pytest
from datasets import Dataset, DatasetDict

from euroeval.data_models import BenchmarkConfig, DatasetConfig, Task
from euroeval.generation_utils import extract_few_shot_examples
from euroeval.languages import DANISH
from euroeval.tasks import RC, SENT


@pytest.mark.parametrize(
    ("task", "field", "examples"),
    [
        (
            SENT,
            "text",
            [
                {"text": "a" * 511, "label": "positive"},
                {"text": "b" * 512, "label": "positive"},
            ],
        ),
        (
            RC,
            "context",
            [
                {
                    "context": "a" * 511,
                    "question": "What?",
                    "answers": {"text": ["a"], "answer_start": [0]},
                },
                {
                    "context": "b" * 512,
                    "question": "What?",
                    "answers": {"text": ["b"], "answer_start": [0]},
                },
            ],
        ),
    ],
)
@pytest.mark.parametrize("itr_idx", [0, 1, 7])
def test_few_shot_prefers_text_under_character_threshold(
    task: Task,
    field: str,
    examples: list[dict[str, object]],
    itr_idx: int,
    benchmark_config: BenchmarkConfig,
) -> None:
    """Select the source text below the initial character-count threshold.

    Args:
        task:
            Classification or question-answering task to exercise.
        field:
            Source field whose character length determines eligibility.
        examples:
            One-word inputs immediately below and at the initial threshold.
        itr_idx:
            Iteration index controlling deterministic sampling.
        benchmark_config:
            Benchmark configuration supplied by the offline fixture.
    """
    dataset_config = DatasetConfig(
        task=task,
        languages=[DANISH],
        num_few_shot_examples=1,
        name="few-shot-character-heuristic",
        labels=["positive"] if task == SENT else None,
    )
    dataset = DatasetDict({"train": Dataset.from_list(mapping=examples)})

    selected = extract_few_shot_examples(
        dataset=dataset,
        dataset_config=dataset_config,
        benchmark_config=benchmark_config,
        itr_idx=itr_idx,
    )

    assert len(selected) == 1
    assert selected[0][field] == "a" * 511
