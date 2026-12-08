"""IFEval instruction-following metric."""

import collections.abc as c
import logging
import typing as t
from pathlib import Path

from ...exceptions import InvalidBenchmark
from ...logging_utils import log_once
from ...nltk_utils import ensure_nltk_packages
from ..base import Metric
from .constraints import ALL_CONSTRAINTS
from .word_counting import WordCountMode

if t.TYPE_CHECKING:
    from datasets.arrow_dataset import Dataset

    from ...data_models import BenchmarkConfig, DatasetConfig

logger = logging.getLogger(__name__)


class IFEvalInstructionAccuracy(Metric):
    """Metric for instruction-level accuracy using IFEval methodology."""

    def __init__(self, *, word_count_mode: WordCountMode = "multilingual") -> None:
        """Initialise the metric with a word-count convention.

        Args:
            word_count_mode: Word-counting convention to apply.

        Raises:
            InvalidBenchmark: If the word-count mode is invalid.
        """
        if word_count_mode not in ("multilingual", "ifeval_en"):
            raise InvalidBenchmark(
                f"Unknown IFEval word-count mode: {word_count_mode!r}."
            )
        self.word_count_mode = word_count_mode
        self.downloaded_nltk = False
        name = (
            "instruction_accuracy"
            if word_count_mode == "multilingual"
            else "instruction_accuracy_ifeval_en"
        )
        super().__init__(
            name=name, pretty_name="Instruction Accuracy", postprocessing_fn=None
        )

    def __call__(
        self,
        predictions: c.Sequence,
        references: c.Sequence,
        dataset: "Dataset",
        dataset_config: "DatasetConfig",
        benchmark_config: "BenchmarkConfig",
    ) -> float | None:
        """Calculate instruction-level accuracy.

        Args:
            predictions:
                The model's predictions.
            references:
                The reference data.
            dataset:
                The dataset.
            dataset_config:
                The dataset configuration.
            benchmark_config:
                The benchmark configuration.

        Returns:
            The instruction-level accuracy.

        Raises:
            InvalidBenchmark: If the English compatibility mode is used with a
                non-English dataset.
        """
        language = dataset_config.main_language
        if isinstance(language, tuple):
            language = language[1]
        if (
            self.word_count_mode == "ifeval_en"
            and language.code.split("-")[0].lower() != "en"
        ):
            raise InvalidBenchmark("The ifeval_en word-count mode requires English.")

        if not self.downloaded_nltk:
            ensure_nltk_packages(Path(benchmark_config.cache_dir))
            self.downloaded_nltk = True

        all_results: list[bool] = []
        for pred, ref in zip(predictions, references):
            response = str(pred)

            if not response.strip():
                results = [False] * len(
                    [
                        instruction_id
                        for instruction_id in ref["instruction_id_list"]
                        if instruction_id in ALL_CONSTRAINTS
                    ]
                )
                all_results.extend(results)
                continue

            results: list[bool] = list()
            for instruction_id, kwargs in zip(
                ref["instruction_id_list"], ref["kwargs"]
            ):
                if instruction_id not in ALL_CONSTRAINTS:
                    log_once(
                        f"Skipping unsupported instruction: {instruction_id}",
                        level=logging.WARNING,
                    )
                    continue

                constraint_function = ALL_CONSTRAINTS[instruction_id]
                constraint_kwargs = dict(kwargs)
                constraint_kwargs["word_count_language"] = language.code
                constraint_kwargs["word_count_mode"] = self.word_count_mode
                is_following = constraint_function(response, **constraint_kwargs)
                results.append(is_following)

            all_results.extend(results)
        return sum(all_results) / len(all_results) if all_results else 0.0


instruction_accuracy = IFEvalInstructionAccuracy()
