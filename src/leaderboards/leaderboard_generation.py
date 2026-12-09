"""Generate leaderboard CSV files from the EuroEval results."""

import datetime as dt
import json
import logging
import math
import re
import typing as t
from collections import defaultdict
from collections.abc import Collection
from dataclasses import dataclass
from itertools import chain

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from tqdm.auto import tqdm

from euroeval.constants import ORTHOGONAL_TASKS

from .bootstrap_cis import bootstrap_confidence_intervals, bootstrap_rank_scores
from .constants import (
    INVALID_SCORE_MARKER,
    NUM_BOOTSTRAPS,
    OUTPUT_DIR,
    VARIANT_SUFFIX_RE,
)
from .contamination_canary import filter_leaderboard_records, load_canary_exclusions
from .enums import LeaderboardCategory
from .invalid_results import invalid_datasets_by_model, load_invalid_results
from .link_generation import generate_task_link
from .records import drop_val_duplicates, plain_model_id, strip_note_item
from .result_loading import load_raw_results
from .score_computation import compute_standard_ranks_from_bootstrap_scores
from .score_extraction import extract_model_metadata, group_results_by_model
from .task_metadata import category_includes_task, official_datasets_for_language

logger = logging.getLogger(__name__)


def _create_leaderboard_headers(
    df: pd.DataFrame | pd.Series, leaderboard_configs: dict[str, dict[str, list[str]]]
) -> tuple[list[str], list[str]]:
    """Create the leaderboard headers.

    The first header includes the task types (with links), and the second header
    contains the 'original' header but with html links to the datasets.

    Args:
        df:
            The dataframe.
        leaderboard_configs:
            The leaderboard configurations.

    Returns:
        The first and second header.
    """
    # Extract information from each dataset, and set up an anchor tag template which
    # will replace the dataset column name with a link
    all_datasets = []
    dataset_to_language = {}
    dataset_to_task_info = {}
    for language, tasks in leaderboard_configs.items():
        dataset_link_tag = (
            f"<a href='https://euroeval.com/datasets/{language}#"
            + "{anchor}'>{dataset}</a>"
        )

        language_datasets = list(chain.from_iterable(tasks.values()))
        all_datasets.extend(language_datasets)

        for dataset in language_datasets:
            dataset_to_language[dataset] = (language, dataset_link_tag)

        for task, datasets in tasks.items():
            for dataset in datasets:
                dataset_to_task_info[dataset] = (task, len(datasets))

    top_header = []
    second_header = []
    processed_tasks_per_language: dict[str, set[str]] = {}
    seen_version_col = False
    for id_, col in enumerate(df.columns):
        if (
            task := col.replace(" ", "-").lower().removesuffix("-rate")
        ) in ORTHOGONAL_TASKS:
            top_header.append("")
            task_page = "hallucination-detection" if task == "hallucination" else task
            second_header.append(
                f'<a href="https://euroeval.com/tasks/{task_page}">{col}</a>'
            )

        # Replace dataset columns with task links in the first header, and dataset links
        # in the second header
        elif (leaderboard_col := col.replace("_", "-")) in all_datasets:
            language, dataset_link_tag = dataset_to_language[leaderboard_col]
            task, num_datasets = dataset_to_task_info[leaderboard_col]

            if language not in processed_tasks_per_language:
                processed_tasks_per_language[language] = set()

            if task in processed_tasks_per_language[language]:
                top_header.append("")
                second_header.append(
                    dataset_link_tag.format(anchor=leaderboard_col, dataset=col)
                )
                continue

            task_link = generate_task_link(id_, task)
            if num_datasets > 1:
                task_link = f"~~~{task_link}~~~"

            top_header.append(task_link)
            second_header.append(
                dataset_link_tag.format(anchor=leaderboard_col, dataset=col)
            )
            processed_tasks_per_language[language].add(task)

        # Special case if it's a dataset version column
        else:
            if "version" in col and not seen_version_col:
                top_header.append("<span style='visibility: hidden;'>hidden</span>")
                seen_version_col = True
            else:
                top_header.append("")

            second_header.append(col)

    # Add "Task Type" label to the top-left cell, and make cell (0, 1) invisible to
    # ensure proper alignment
    top_header[0] = (
        "<span style='font-size: 12px; font-weight: normal; opacity: 0.6;'>"
        "Task Type"
        "</span>"
    )
    top_header[1] = "<span style='visibility: hidden;'>dummy</span>"

    return top_header, second_header


def _generate_dataframe(
    model_results: dict[str, dict[str, list[tuple[list[float], float, float]]]],
    metadata_dict: dict[str, dict],
    categories: list[LeaderboardCategory],
    leaderboard_configs: dict[str, dict[str, list[str]]],
    include_dataset_columns: bool,
    language_rank_cache: dict[tuple[str, str, tuple[str, ...], tuple[str, ...]], dict]
    | None = None,
    invalid_datasets: dict[str, set[str]] | None = None,
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Generate DataFrames from the model results.

    Args:
        model_results:
            The model results.
        metadata_dict:
            The metadata.
        categories:
            The categories of leaderboards to generate.
        leaderboard_configs:
            The leaderboard configurations.
        include_dataset_columns:
            Whether to include dataset columns in the DataFrame.
        language_rank_cache (optional):
            Shared cache for monolingual rank-score confidence intervals.
        invalid_datasets (optional):
            Model ID to the datasets on which its result is invalid. These results
            are shown, marked as invalid, but left out of aggregated scores and ranks.

    Returns:
        A list of pairs (df, df_simplified), where df is the full leaderboard DataFrame
        and df_simplified is the simplified version.
    """
    if invalid_datasets is None:
        invalid_datasets = {}
    ranked_model_results = {
        model_id: {
            dataset: scores
            for dataset, scores in results.items()
            if dataset not in invalid_datasets.get(model_id, set())
        }
        for model_id, results in model_results.items()
    }

    category_to_datasets, category_to_orthogonal_datasets = (
        _build_category_dataset_maps(categories, leaderboard_configs)
    )

    dfs: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    for category in categories:
        (
            eligible_model_results,
            language_to_required_datasets,
            ranks,
            all_standard_ranks,
        ) = _compute_eligible_models_and_ranks(
            model_results=ranked_model_results,
            category=category,
            category_to_datasets=category_to_datasets,
            category_to_orthogonal_datasets=category_to_orthogonal_datasets,
            leaderboard_configs=leaderboard_configs,
            language_rank_cache=language_rank_cache,
            metadata_dict=metadata_dict,
        )

        orthogonal_scores_by_plain = _collect_orthogonal_scores(
            model_results=model_results,
            category=category,
            category_to_orthogonal_datasets=category_to_orthogonal_datasets,
        )

        data_dict: dict[str, list] = defaultdict(list)
        for model_id, results in model_results.items():
            model_metadata = metadata_dict.get(model_id, {})
            generative_type = model_metadata.get("generative_type")
            zero_shot_classifier = (
                model_metadata.get("model_type") == "zero_shot_classifier"
            )
            if category == LeaderboardCategory.CHAT:
                # Only include zero-shot rows for the Chat category
                suffix_match = VARIANT_SUFFIX_RE.search(model_id)
                is_zero_shot_row = (
                    suffix_match is not None and "zero-shot" in suffix_match.group()
                )
                if (
                    generative_type not in ("instruction_tuned", "reasoning")
                    or not is_zero_shot_row
                ):
                    continue
            # Skip encoders (generative_type is None) for generative category
            if category == LeaderboardCategory.GENERATIVE and (
                generative_type is None or zero_shot_classifier
            ):
                continue
            if category == LeaderboardCategory.UNDERSTANDING and zero_shot_classifier:
                continue
            model_values = _build_model_row_data(
                model_id=model_id,
                results=results,
                eligible_model_results=eligible_model_results,
                all_standard_ranks=all_standard_ranks,
                ranks=ranks,
                category=category,
                language_to_required_datasets=language_to_required_datasets,
                leaderboard_configs=leaderboard_configs,
                category_to_datasets=category_to_datasets,
                category_to_orthogonal_datasets=category_to_orthogonal_datasets,
                orthogonal_scores_by_plain=orthogonal_scores_by_plain,
                metadata_dict=metadata_dict,
                invalid_datasets=invalid_datasets.get(model_id, set()),
            )
            for key, value in model_values.items():
                data_dict[key].append(value)

            assert len({len(values) for values in data_dict.values()}) == 1, (
                f"Length of data_dict values must be equal, but got "
                f"{ {key: len(values) for key, values in data_dict.items()} }."
            )

        rank_cols = ["rank", "mean_rank_score"]
        if len(leaderboard_configs) > 1:
            rank_cols += list(leaderboard_configs.keys())

        df = pd.DataFrame(data_dict)
        if not df.empty:
            df = df.sort_values(by="rank", na_position="last").reset_index(drop=True)
            df = _format_ordinal_rank_column(df, rank_cols)
            df.columns = df.columns.str.replace("-", "_")

        orthogonal_cols = list(
            {
                orthogonal_task.replace("-", "_")
                for orthogonal_task in category_to_orthogonal_datasets[
                    category
                ].values()
            }
        )
        dataset_cols = [
            dataset.replace("-", "_")
            for dataset in category_to_datasets[category]
            if dataset not in category_to_orthogonal_datasets[category]
        ]
        df = _reorder_columns(
            df=df,
            category=category,
            category_to_orthogonal_datasets=category_to_orthogonal_datasets,
            category_to_datasets=category_to_datasets,
            rank_cols=rank_cols,
            include_dataset_columns=include_dataset_columns,
        )

        df = _filter_orthogonal_only_models(
            df=df,
            category=category,
            orthogonal_cols=orthogonal_cols,
            dataset_cols=dataset_cols,
            rank_cols=rank_cols,
        )

        df = _apply_display_transforms(
            df=df,
            category_to_orthogonal_datasets=category_to_orthogonal_datasets,
            category=category,
        )

        df, df_simplified = _create_simplified_and_rename(
            df=df,
            rank_cols=rank_cols,
            category_to_orthogonal_datasets=category_to_orthogonal_datasets,
            category=category,
        )

        assert isinstance(df, pd.DataFrame)
        dfs.append((df, df_simplified))

    return dfs


def _apply_display_transforms(
    df: pd.DataFrame,
    category_to_orthogonal_datasets: dict[str, dict[str, str]],
    category: str,
) -> pd.DataFrame:
    """Apply display transforms: booleans to symbols, generative_type to emojis.

    Args:
        df:
            The DataFrame to transform.
        category_to_orthogonal_datasets:
            Category to orthogonal datasets mapping.
        category:
            The current category.

    Returns:
        The transformed DataFrame.
    """
    if df.empty:
        return df.drop(columns="model_type")

    boolean_columns = ["commercial", "merge", "open", "trained_from_scratch"]
    for col in boolean_columns:
        df[col] = df[col].apply(lambda x: "✓" if x else "✗")

    for orthogonal_task in category_to_orthogonal_datasets[category].values():
        col_name = orthogonal_task.replace("-", "_")
        df[col_name] = df.apply(
            lambda row: (
                row[col_name]
                if row.generative_type in ["instruction_tuned", "reasoning"]
                else "N/A"
            ),
            axis=1,
        )

    generative_type_emoji_mapping = {
        "base": "🧠",
        "instruction_tuned": "📝",
        "reasoning": "🤔",
    }
    df["generative_type"] = df.apply(
        lambda row: (
            "🎯"
            if row.get("model_type") == "zero_shot_classifier"
            else generative_type_emoji_mapping.get(row.generative_type, "🔍")
        ),
        axis=1,
    )
    return df.drop(columns="model_type")


def _build_category_dataset_maps(
    categories: list[LeaderboardCategory],
    leaderboard_configs: dict[str, dict[str, list[str]]],
) -> "tuple[dict[str, list[str]], dict[str, dict[str, str]]]":
    """Build category to datasets and orthogonal datasets mappings.

    Args:
        categories:
            The categories of leaderboards to generate.
        leaderboard_configs:
            The leaderboard configurations.

    Returns:
        Tuple of (category_to_datasets, category_to_orthogonal_datasets).
    """
    category_to_datasets = {
        category: [
            dataset
            for config in leaderboard_configs.values()
            for task, task_datasets in config.items()
            for dataset in task_datasets
            if category_includes_task(category=category, task=task)
        ]
        for category in categories
    }

    category_to_orthogonal_datasets = {
        category: {
            dataset: task
            for config in leaderboard_configs.values()
            for task, task_datasets in config.items()
            for dataset in task_datasets
            if task in ORTHOGONAL_TASKS
            and category_includes_task(category=category, task=task)
        }
        for category in categories
    }

    return (  # ty: ignore[invalid-return-type]
        category_to_datasets,
        category_to_orthogonal_datasets,
    )


def _build_model_row_data(
    model_id: str,
    results: dict[str, list[tuple[list[float], float, float]]],
    eligible_model_results: dict[
        str, dict[str, list[tuple[list[float], float, float]]]
    ],
    all_standard_ranks: dict,
    ranks: dict[str, dict[str, dict[str, dict[str, float]]]],
    category: str,
    language_to_required_datasets: dict[str, list[str]],
    leaderboard_configs: dict[str, dict[str, list[str]]],
    category_to_datasets: dict[str, list[str]],
    category_to_orthogonal_datasets: dict[str, dict[str, str]],
    orthogonal_scores_by_plain: dict[
        str, dict[str, tuple[float, float | None, int | None]]
    ],
    metadata_dict: dict[str, dict],
    invalid_datasets: set[str],
) -> dict[str, t.Any]:
    """Build the data dictionary entry for a single model row.

    Args:
        model_id:
            The model id.
        results:
            The model results for this model.
        eligible_model_results:
            The eligible model results.
        all_standard_ranks:
            The standard ranks.
        ranks:
            The ranks dictionary.
        category:
            The current category.
        language_to_required_datasets:
            Language to required datasets mapping.
        leaderboard_configs:
            The leaderboard configurations.
        category_to_datasets:
            Category to datasets mapping.
        category_to_orthogonal_datasets:
            Category to orthogonal datasets mapping.
        orthogonal_scores_by_plain:
            Orthogonal scores by plain model id.
        metadata_dict:
            The metadata dictionary.
        invalid_datasets:
            The datasets on which this model's result is invalid. Their scores, and
            the orthogonal task scores they contribute to, are marked as invalid.

    Returns:
        Dictionary with all values for this model row.

    Raises:
        ValueError:
            If duplicate records are found for a dataset.
    """
    has_all_datasets = model_id in eligible_model_results

    rank = all_standard_ranks.get(model_id, {}).get(category, math.nan)
    cat_ranks = ranks.get(model_id, {}).get(category, {})
    rank_data = cat_ranks.get("overall", {})
    mean_rank_score_str = _format_rank_score(rank_data) if has_all_datasets else "-"
    if mean_rank_score_str == "-":
        rank = math.nan
    language_ranks = cat_ranks.copy()
    language_ranks.pop("overall", None)

    for lang in leaderboard_configs:
        if lang not in language_ranks:
            language_ranks[lang] = {}

    language_ranks_scores = {
        lang: _format_rank_score(entry)
        if all(ds in results for ds in language_to_required_datasets.get(lang, []))
        else "-"
        for lang, entry in language_ranks.items()
    }

    default_dataset_values = (
        {ds: float("nan") for ds in category_to_datasets[category]}
        | {f"{ds}_version": "-" for ds in category_to_datasets[category]}
        | {f"{ds}_failures": "-" for ds in category_to_datasets[category]}
        | {f"{ds}_scored": "-" for ds in category_to_datasets[category]}
    )
    default_orthogonal_values = {
        task: float("nan")
        for task in category_to_orthogonal_datasets[category].values()
    }

    orthogonal_scores: dict[str, list[tuple[float, float | None, int | None]]] = (
        defaultdict(list)
    )
    invalid_orthogonal_tasks: set[str] = set()
    for dataset, score_uncertainty_and_df in orthogonal_scores_by_plain.get(
        plain_model_id(model_id), {}
    ).items():
        orthogonal_task = category_to_orthogonal_datasets[category][dataset]
        orthogonal_scores[orthogonal_task].append(score_uncertainty_and_df)
        if dataset in invalid_datasets:
            invalid_orthogonal_tasks.add(orthogonal_task)

    total_results = {}
    for dataset in category_to_datasets[category]:
        if dataset in results:
            scores = results[dataset]
            if len(scores) > 2:
                raise ValueError(
                    f"Model {model_id!r} has {len(scores)} scores for "
                    f"dataset {dataset!r} (expected at most 2, one per "
                    f"metric): {[score for _, score, _ in scores]}. This "
                    "indicates duplicate records survived deduplication."
                )
        else:
            scores = [(list(), float("nan"), 0)]
        main_score = scores[0][1]
        if not math.isnan(main_score):
            score_str = " / ".join(
                _format_dataset_score(
                    raw_scores=raw_scores,
                    total_score=total_score,
                    std_err=std_err,
                    is_european_values=(
                        category_to_orthogonal_datasets[category].get(dataset)
                        == "european-values"
                    ),
                )
                for raw_scores, total_score, std_err in scores
            )
        else:
            score_str = "-"
        if dataset in invalid_datasets and score_str != "-":
            score_str = f"{score_str} {INVALID_SCORE_MARKER}"
        total_results[dataset] = score_str

    orthogonal_task_scores: dict[str, float | str] = {}
    for task, dataset_scores in orthogonal_scores.items():
        if not dataset_scores:
            orthogonal_task_scores[task] = float("nan")
            continue
        point = np.mean([score for score, _, _ in dataset_scores]).item()
        uncertainties = [std_err for _, std_err, _ in dataset_scores]
        if all(std_err is not None for std_err in uncertainties):
            halfwidth = _orthogonal_interval_halfwidth(
                task=task, dataset_scores=dataset_scores
            )
            orthogonal_task_scores[task] = f"{point:,.2f} ± {halfwidth:,.2f}"
        else:
            orthogonal_task_scores[task] = (
                f"{point:,.2f}" if task == "european-values" else point
            )
        if task in invalid_orthogonal_tasks:
            task_score = orthogonal_task_scores[task]
            if not isinstance(task_score, str):
                task_score = f"{task_score:,.2f}"
            orthogonal_task_scores[task] = f"{task_score} {INVALID_SCORE_MARKER}"

    metadata = {
        key: value
        for key, value in metadata_dict[model_id].items()
        if not key.endswith(("_version", "_failures", "_scored"))
        or key.removesuffix("_version")
        .removesuffix("_failures")
        .removesuffix("_scored")
        in category_to_datasets[category]
    }

    model_url = metadata.get("model_url")
    # Every Chat row is zero-shot by construction (filtered above), so the
    # note would be redundant there; drop it from the displayed id only.
    display_model_id = (
        strip_note_item(model_id=model_id, note_item="zero-shot") or model_id
        if category == LeaderboardCategory.CHAT
        else model_id
    )
    display_model = (
        f"<a href='{model_url}'>{display_model_id}</a>"
        if model_url
        else display_model_id
    )

    model_values = (
        dict(model=display_model, rank=rank, mean_rank_score=mean_rank_score_str)
        | default_orthogonal_values
        | default_dataset_values
        | orthogonal_task_scores
        | metadata
        | language_ranks_scores
        | total_results
    )
    for key, value in model_values.items():
        if isinstance(value, float):
            model_values[key] = round(value, 2)

    return model_values


def _format_dataset_score(
    *,
    raw_scores: list[float],
    total_score: float,
    std_err: float,
    is_european_values: bool,
) -> str:
    """Format a dataset score and its applicable confidence interval.

    Returns:
        The formatted score, with a confidence halfwidth when available.
    """
    if not math.isfinite(std_err):
        return f"{total_score:,.2f}"
    multiplier = (
        float(student_t.ppf(0.975, len(raw_scores) - 1))
        if is_european_values and len(raw_scores) >= 2
        else 1.96
    )
    return f"{total_score:,.2f} ± {multiplier * std_err:,.2f}"


def _format_rank_score(entry: object) -> str:
    """Render a point and conservative percentile margin, or "-".

    Args:
        entry:
            The dict to format.

    Returns:
        The formatted string.
    """
    if not isinstance(entry, dict):
        return "-"
    score = entry.get("score", float("nan"))
    ci_lower = entry.get("ci_lower", float("nan"))
    ci_upper = entry.get("ci_upper", float("nan"))
    if not (isinstance(score, (int, float)) and math.isfinite(score)):
        return "-"
    if (
        isinstance(ci_lower, int | float)
        and math.isfinite(ci_lower)
        and isinstance(ci_upper, int | float)
        and math.isfinite(ci_upper)
    ):
        margin = max(abs(score - ci_lower), abs(ci_upper - score))
        return f"{score:.2f} ± {margin:.2f}"
    return f"{score:.2f}"


def _orthogonal_interval_halfwidth(
    *, task: str, dataset_scores: list[tuple[float, float | None, int | None]]
) -> float:
    """Calculate an aggregate halfwidth from available dataset standard errors.

    Args:
        task: Orthogonal task identifying the applicable uncertainty model.
        dataset_scores: Points, valid standard errors and optional repeat degrees.

    Returns:
        Approximate 95% halfwidth under independent dataset errors.
    """
    sum_squared_errors = sum(
        std_err**2 for _, std_err, _ in dataset_scores if std_err is not None
    )
    aggregate_se = math.sqrt(sum_squared_errors) / len(dataset_scores)
    if task != "european-values":
        return 1.96 * aggregate_se
    if sum_squared_errors == 0:
        return 0.0
    degrees_of_freedom = sum_squared_errors**2 / sum(
        std_err**4 / df
        for _, std_err, df in dataset_scores
        if std_err is not None and df is not None
    )
    return float(student_t.ppf(0.975, degrees_of_freedom) * aggregate_se)


def _collect_orthogonal_scores(
    model_results: dict[str, dict[str, list[tuple[list[float], float, float]]]],
    category: str,
    category_to_orthogonal_datasets: dict[str, dict[str, str]],
) -> dict[str, dict[str, tuple[float, float | None, int | None]]]:
    """Collect orthogonal scores keyed by plain model id.

    Args:
        model_results:
            The model results.
        category:
            The current category.
        category_to_orthogonal_datasets:
            Category to orthogonal datasets mapping.

    Returns:
        Dictionary mapping model ids and datasets to scores and usable standard errors.
    """
    orthogonal_scores_by_model: dict[
        str, dict[str, tuple[float, float | None, int | None]]
    ] = defaultdict(dict)
    for other_model_id, other_results in model_results.items():
        for dataset in category_to_orthogonal_datasets[category]:
            if dataset not in other_results:
                continue
            raw_scores, main_score, std_err = other_results[dataset][0]
            if not math.isfinite(main_score):
                continue
            usable_std_err = (
                std_err
                if len([score for score in raw_scores if math.isfinite(score)]) >= 2
                and math.isfinite(std_err)
                and std_err >= 0
                else None
            )
            orthogonal_task = category_to_orthogonal_datasets[category][dataset]
            degrees_of_freedom = (
                len([score for score in raw_scores if math.isfinite(score)]) - 1
                if orthogonal_task == "european-values" and usable_std_err is not None
                else None
            )
            orthogonal_scores_by_model[plain_model_id(other_model_id)][dataset] = (
                main_score,
                usable_std_err,
                degrees_of_freedom,
            )
    return orthogonal_scores_by_model


def _compute_eligible_models_and_ranks(
    model_results: dict[str, dict[str, list[tuple[list[float], float, float]]]],
    category: LeaderboardCategory,
    category_to_datasets: dict[str, list[str]],
    category_to_orthogonal_datasets: dict[str, dict[str, str]],
    leaderboard_configs: dict[str, dict[str, list[str]]],
    language_rank_cache: dict[tuple[str, str, tuple[str, ...], tuple[str, ...]], dict]
    | None = None,
    metadata_dict: dict[str, dict] | None = None,
) -> "tuple[dict[str, dict[str, list[tuple[list[float], float, float]]]], dict[str, list[str]], dict, dict]":  # noqa: E501
    """Compute eligible models and bootstrap ranks for a category.

    Computes both displayed rank scores (for the "Rank score" column) and
    ordinal ranks from the SAME bootstrap distribution over the eligible model
    set, ensuring consistency between the two.

    For multilingual leaderboards, per-language rank score columns are computed
    using each language's monolingual eligible set, matching the corresponding
    monolingual leaderboard. The overall "Rank score" and ordinal "Rank" remain
    pan-leaderboard.

    Args:
        model_results:
            The model results.
        category:
            The current category.
        category_to_datasets:
            Category to datasets mapping.
        category_to_orthogonal_datasets:
            Category to orthogonal datasets mapping.
        leaderboard_configs:
            The leaderboard configurations.
        language_rank_cache (optional):
            Shared cache for monolingual rank-score confidence intervals.
        metadata_dict (optional):
            Model metadata used to exclude zero-shot classifiers from the
            understanding leaderboard.

    Returns:
        Tuple of (eligible_model_results, language_to_required_datasets,
        ranks, all_standard_ranks). Ranks are the displayed rank scores
        (model_id -> category -> language -> {"score", "ci_lower", "ci_upper"}),
        all_standard_ranks are the ordinal ranks (model_id -> category -> int).
    """
    if not model_results:
        return {}, {}, {}, {}

    required_datasets = [
        ds
        for ds in sorted(category_to_datasets[category])
        if ds not in category_to_orthogonal_datasets[category]
    ]

    # Sort for deterministic iteration.
    def is_eligible_understanding_model(model_id: str) -> bool:
        """Check the category's model-type restriction for a model.

        Args:
            model_id:
                The model identifier.

        Returns:
            Whether the model is permitted in this category's rank pool.
        """
        return not (
            category == LeaderboardCategory.UNDERSTANDING
            and metadata_dict is not None
            and metadata_dict.get(model_id, {}).get("model_type")
            == "zero_shot_classifier"
        )

    eligible_model_results = {
        mid: model_results[mid]
        for mid in sorted(model_results.keys())
        if all(ds in model_results[mid] for ds in required_datasets)
        and is_eligible_understanding_model(mid)
    }

    language_to_required_datasets = {
        language: [
            dataset
            for task, task_datasets in config.items()
            for dataset in task_datasets
            if category_includes_task(category=category, task=task)
            and task not in ORTHOGONAL_TASKS
        ]
        for language, config in leaderboard_configs.items()
    }

    # Compute bootstrap distributions for overall rank score and ordinal ranks.
    bootstrap_scores = bootstrap_rank_scores(
        model_results=eligible_model_results,
        configs=leaderboard_configs,
        n_bootstraps=NUM_BOOTSTRAPS,
        seed=42,
        categories=(category,),
    )

    # Displayed rank scores (median + percentile CI).
    ranks = bootstrap_confidence_intervals(bootstrap_scores)

    # Ordinal ranks from paired-bootstrap method.
    all_standard_ranks = compute_standard_ranks_from_bootstrap_scores(
        bootstrap_scores=bootstrap_scores, alpha=0.05
    )

    if language_rank_cache is None:
        language_rank_cache = {}
    if len(leaderboard_configs) == 1:
        language = next(iter(leaderboard_configs))
        cache_key = _language_rank_cache_key(
            language=language,
            category=category,
            required_datasets=required_datasets,
            eligible_model_results=eligible_model_results,
        )
        language_rank_cache[cache_key] = ranks

    # For multilingual leaderboards, compute per-language rank scores using
    # each language's monolingual eligible set. This ensures the per-language
    # columns match the corresponding monolingual leaderboards.
    if len(leaderboard_configs) > 1:
        for language, lang_config in leaderboard_configs.items():
            lang_required = language_to_required_datasets[language]
            lang_eligible = {
                mid: model_results[mid]
                for mid in sorted(model_results.keys())
                if all(ds in model_results[mid] for ds in lang_required)
                and is_eligible_understanding_model(mid)
            }
            cache_key = _language_rank_cache_key(
                language=language,
                category=category,
                required_datasets=lang_required,
                eligible_model_results=lang_eligible,
            )
            if cache_key not in language_rank_cache:
                lang_bootstrap = bootstrap_rank_scores(
                    model_results=lang_eligible,
                    configs={language: lang_config},
                    n_bootstraps=NUM_BOOTSTRAPS,
                    seed=42,
                    categories=(category,),
                )
                language_rank_cache[cache_key] = bootstrap_confidence_intervals(
                    bootstrap_scores=lang_bootstrap
                )
            lang_ranks = language_rank_cache[cache_key]
            # Merge per-language scores into ranks.
            for model_id, model_data in lang_ranks.items():
                if model_id not in ranks:
                    ranks[model_id] = {}
                if category not in ranks[model_id]:
                    ranks[model_id][category] = {}
                # Copy the language-specific rank score (preserves overall).
                if language in model_data.get(category, {}):
                    ranks[model_id][category][language] = model_data[category][language]

    return (
        eligible_model_results,
        language_to_required_datasets,
        ranks,
        all_standard_ranks,
    )


def _language_rank_cache_key(
    language: str,
    category: str,
    required_datasets: list[str],
    eligible_model_results: dict[
        str, dict[str, list[tuple[list[float], float, float]]]
    ],
) -> tuple[str, str, tuple[str, ...], tuple[str, ...]]:
    """Create a cache key for monolingual rank-score confidence intervals.

    Args:
        language:
            The language name.
        category:
            The leaderboard category.
        required_datasets:
            The datasets required for monolingual eligibility.
        eligible_model_results:
            The eligible model results.

    Returns:
        A cache key that is stable across monolingual and multilingual calls in
        the same leaderboard-generation run.
    """
    return (
        language,
        category,
        tuple(sorted(required_datasets)),
        tuple(sorted(eligible_model_results)),
    )


def _create_simplified_and_rename(
    df: pd.DataFrame,
    rank_cols: list[str],
    category_to_orthogonal_datasets: dict[str, dict[str, str]],
    category: str,
) -> "tuple[pd.DataFrame, pd.DataFrame]":
    """Create simplified DataFrame and rename columns for display.

    Args:
        df:
            The full DataFrame.
        rank_cols:
            The rank column names.
        category_to_orthogonal_datasets:
            Category to orthogonal datasets mapping.
        category:
            The current category.

    Returns:
        Tuple of (df, df_simplified) with renamed columns.
    """
    df_simplified = df[
        [
            "rank",
            "model",
            "mean_rank_score",
            "generative_type",
            "open",
            "commercial",
            "merge",
            "trained_from_scratch",
            "parameters",
            "vocabulary_size",
            "context",
        ]
    ]
    df_simplified = df_simplified.loc[df_simplified["rank"] != "-"]
    df_simplified = df_simplified.convert_dtypes()

    renaming_dict = (
        {
            "model": "Model",
            "generative_type": "Type",
            "rank": "Rank",
            "parameters": "Parameters",
            "vocabulary_size": "Vocabulary",
            "context": "Context",
            "commercial": "Commercial",
            "merge": "Merge",
            "open": "Open",
            "release_date": "Release Date",
            "trained_from_scratch": "Trained from scratch",
        }
        | {"mean_rank_score": "Rank score"}
        | {rank_col: rank_col.title() for rank_col in rank_cols[2:]}
        | {
            orthogonal_task.replace("-", "_"): (
                "Hallucination Rate"
                if orthogonal_task == "hallucination"
                else orthogonal_task.replace("-", " ").title()
            )
            for orthogonal_task in category_to_orthogonal_datasets[category].values()
        }
    )
    df = df.rename(renaming_dict, axis="columns")

    return df, df_simplified


def _filter_orthogonal_only_models(
    df: pd.DataFrame,
    category: str,
    orthogonal_cols: list[str],
    dataset_cols: list[str],
    rank_cols: list[str],
) -> pd.DataFrame:
    """Filter out models with only orthogonal values.

    Args:
        df:
            The DataFrame to filter.
        category:
            The current category.
        orthogonal_cols:
            The orthogonal column names.
        dataset_cols:
            The dataset column names.
        rank_cols:
            The rank column names.

    Returns:
        The filtered DataFrame.
    """
    if df.empty:
        return df

    num_before = len(df)
    value_cols = [col for col in dataset_cols + rank_cols[1:] if col in df.columns]
    model_ids_with_dataset_values = df.query(
        " or ".join([f"({col} != '-')" for col in value_cols])
    ).model.tolist()
    model_ids_with_orthogonal_values = df[
        df[orthogonal_cols].notna().any(axis=1)
    ].model.tolist()
    model_ids_to_drop = set(model_ids_with_orthogonal_values) - set(
        model_ids_with_dataset_values
    )
    df = df[~df.model.isin(model_ids_to_drop)].reset_index(drop=True)
    num_after = len(df)
    if num_after < num_before:
        logger.info(
            f"Dropped {num_before - num_after:,} models from the {category!r} "
            "leaderboard that had only orthogonal scores but no dataset scores."
        )
    return df


def _format_ordinal_rank_column(df: pd.DataFrame, rank_cols: list[str]) -> pd.DataFrame:
    """Format the ordinal rank column with sentinel for NaN.

    Args:
        df:
            The DataFrame to format.
        rank_cols:
            The rank column names.

    Returns:
        The formatted DataFrame.
    """
    df["rank"] = [
        str(int(value))
        if isinstance(value, (int, float)) and math.isfinite(value)
        else "-"
        for value in df["rank"]
    ]
    for col in rank_cols[1:]:
        df[col] = [v if isinstance(v, str) and v != "-" else "-" for v in df[col]]
    return df


def _reorder_columns(
    df: pd.DataFrame,
    category: str,
    category_to_orthogonal_datasets: dict[str, dict[str, str]],
    category_to_datasets: dict[str, list[str]],
    rank_cols: list[str],
    include_dataset_columns: bool,
) -> pd.DataFrame:
    """Reorder DataFrame columns to the standard order.

    Args:
        df:
            The DataFrame to reorder.
        category:
            The current category.
        category_to_orthogonal_datasets:
            Category to orthogonal datasets mapping.
        category_to_datasets:
            Category to datasets mapping.
        rank_cols:
            The rank column names.
        include_dataset_columns:
            Whether to include dataset columns.

    Returns:
        The DataFrame with reordered columns.
    """
    orthogonal_cols = list(
        {
            orthogonal_task.replace("-", "_")
            for orthogonal_task in category_to_orthogonal_datasets[category].values()
        }
    )
    dataset_cols = [
        dataset.replace("-", "_")
        for dataset in category_to_datasets[category]
        if dataset not in category_to_orthogonal_datasets[category]
    ]
    cols = (
        ["rank", "model", "mean_rank_score"]
        + orthogonal_cols
        + [
            "generative_type",
            "model_type",
            "open",
            "commercial",
            "merge",
            "trained_from_scratch",
            "release_date",
            "parameters",
            "vocabulary_size",
            "context",
        ]
        + rank_cols[2:]
    )
    if include_dataset_columns:
        cols += dataset_cols
        cols += [f"{dataset}_version" for dataset in dataset_cols]
        cols += [f"{dataset}_failures" for dataset in dataset_cols]
        cols += [f"{dataset}_scored" for dataset in dataset_cols]
    if df.empty:
        # Preserve the output schema even when the scope or category has no models.
        return df.reindex(columns=cols)
    if "model_type" not in df:
        df = df.assign(model_type=None)
    return df[cols]


@dataclass
class PreparedLeaderboardResults:
    """Results prepared once for all scopes in one generation run."""

    model_results: dict[str, dict[str, list[tuple[list[float], float, float]]]]
    metadata: dict[str, dict]
    invalid_datasets: dict[str, set[str]]


def generate_leaderboard(
    leaderboard_name: str,
    language_names: list[str],
    categories: list[LeaderboardCategory],
    force: bool,
    language_rank_cache: dict[tuple[str, str, tuple[str, ...], tuple[str, ...]], dict]
    | None = None,
    prepared_results: PreparedLeaderboardResults | None = None,
) -> None:
    """Generate leaderboard CSV files from the EuroEval results.

    Args:
        leaderboard_name:
            The slug used in output filenames (e.g. ``"danish"``,
            ``"scandinavian"``).
        language_names:
            The languages the leaderboard covers. Each name must resolve via
            ``euroeval.languages``; the official leaderboard datasets are
            derived from the lib for each.
        categories:
            The categories of leaderboards to generate. Should be a list containing
            "generative" and/or "all_models".
        force:
            Force the generation of the leaderboard, even if no updates are found.
        language_rank_cache (optional):
            Shared cache for monolingual rank-score confidence intervals.
        prepared_results (optional):
            Run-scoped globally prepared results. When omitted, standalone generation
            prepares raw results with the current durable exclusions.
    """
    leaderboard_title = leaderboard_name.replace("_", " ").title()

    logger.info(f"Generating {leaderboard_title} leaderboard...")

    # Derive per-language task→dataset configs from `euroeval`. The canonical
    # task/dataset/metric metadata lives in the library.
    configs: dict[str, dict[str, list[str]]] = {
        language: dict(official_datasets_for_language(language))
        for language in language_names
    }

    datasets = [
        dataset
        for config in configs.values()
        for task_datasets in config.values()
        for dataset in task_datasets
    ]

    # Variant selection and metadata extraction use full global coverage; only then
    # project the prepared snapshot into this leaderboard's task scope.
    if prepared_results is None:
        excluded_models = load_canary_exclusions()
        prepared_results = prepare_leaderboard_results(
            results=load_raw_results(refresh_bucket=True),
            excluded_models=excluded_models,
        )
    model_results = {
        model_id: {
            dataset: scores
            for dataset, scores in results_by_dataset.items()
            if dataset in datasets
        }
        for model_id, results_by_dataset in prepared_results.model_results.items()
        if any(dataset in datasets for dataset in results_by_dataset)
    }
    invalid_datasets = prepared_results.invalid_datasets
    metadata_dict = prepared_results.metadata

    # Only include dataset columns in monolingual leaderboards
    include_dataset_columns = len(configs) == 1

    # Generate the leaderboard and store it to disk.
    # Ranks are computed per-category from the eligible model set, ensuring
    # that displayed "Rank score" and ordinal "Rank" are derived from the
    # same bootstrap distribution.
    df_pairs = _generate_dataframe(
        model_results=model_results,
        metadata_dict=metadata_dict,
        categories=categories,
        leaderboard_configs=configs,
        include_dataset_columns=include_dataset_columns,
        language_rank_cache=language_rank_cache,
        invalid_datasets=invalid_datasets,
    )

    for category, df_pair in tqdm(
        zip(categories, df_pairs),
        total=len(categories),
        desc=f"Generating {leaderboard_title} categories",
    ):
        df, df_simplified = df_pair

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        leaderboard_path = OUTPUT_DIR / f"{leaderboard_name}_{category}.csv"
        simplified_leaderboard_path = (
            OUTPUT_DIR / f"{leaderboard_name}_{category}_simplified.csv"
        )

        # Check if anything got updated
        new_records: list[str] = []
        schema_changed = False
        # Exclude columns that change even when a model's own performance does
        # not, so that adding one new model doesn't flag nearly every existing
        # model as "updated":
        #   * the ordinal "Rank" column (a position relative to the pool);
        #   * the "Rank score" column and the per-language rank columns
        #     (bootstrap scores are population-relative, so they shift when the
        #     eligible model set changes);
        #   * the per-dataset "_version"/"_failures"/"_scored" companion columns.
        # The remaining columns are the per-dataset scores, which only change
        # when the model itself is re-evaluated — and additions/removals are
        # still caught by the membership check below, so the CSV is always
        # rewritten when it genuinely needs to be.
        rank_score_columns = {"Rank score"}
        if len(configs) > 1:
            rank_score_columns |= {language.title() for language in configs}
        comparison_columns = [
            col
            for col in df.columns
            if col.lower() != "rank"
            and col not in rank_score_columns
            and not col.endswith(("_version", "_failures", "_scored"))
        ]
        if leaderboard_path.exists() and not force:
            old_df = pd.read_csv(leaderboard_path, header=0, skiprows=1)
            old_df.columns = [
                re.sub(r"<a href=['\"].*?['\"]>(.*?)</a>", r"\1", col)
                for col in old_df.columns
            ]
            # Identify new columns (in new df but not in old, excluding rank columns for
            # schema change detection)
            old_comparison_columns = [
                col
                for col in old_df.columns
                if col.lower() != "rank"
                and col not in rank_score_columns
                and not col.endswith(("_version", "_failures", "_scored"))
            ]
            new_columns = set(comparison_columns) - set(old_comparison_columns)
            removed_columns = set(old_comparison_columns) - set(comparison_columns)
            schema_changed = bool(new_columns) or bool(removed_columns)
            # Compute common columns for score comparison (intersection)
            common_columns = [
                col for col in comparison_columns if col in old_comparison_columns
            ]
            # Compare models on common columns using a one-time index instead of
            # reparsing a DataFrame query for each model.
            old_by_model = old_df.set_index("Model", drop=False)
            new_by_model = df.set_index("Model", drop=False)
            old_model_ids = set(old_by_model.index)
            new_model_ids = set(new_by_model.index)
            for model_id in old_model_ids | new_model_ids:
                model_is_new = (
                    model_id in new_model_ids and model_id not in old_model_ids
                )
                model_is_removed = (
                    model_id in old_model_ids and model_id not in new_model_ids
                )
                if model_is_new or model_is_removed:
                    new_records.append(model_id)
                    continue

                # Compare on common columns only
                old_model_row = old_by_model.loc[model_id, common_columns]
                new_model_row = new_by_model.loc[model_id, common_columns]
                # Normalise placeholders to NaN for comparison ("-", "N/A", "?", "" all
                # mean missing). Keep formatted scores like "60.17 ± 1.40" as-is.

                def normalise_score(x: float | str) -> float | str:
                    """Normalise missing-score placeholders for comparison.

                    Args:
                        x:
                            Score value to normalise.

                    Returns:
                        NaN for missing values, otherwise the trimmed string.
                    """
                    if pd.isna(x):
                        return float("nan")
                    s = str(x).strip()
                    if s in {"-", "N/A", "?", ""}:
                        return float("nan")
                    return s

                old_model_results = old_model_row.map(normalise_score).reset_index(
                    drop=True
                )
                new_model_results = new_model_row.map(normalise_score).reset_index(
                    drop=True
                )
                # Fill NaN with sentinel for comparison (missing = missing is equal)
                model_has_changed_scores = not (
                    old_model_results.fillna(-999).equals(
                        new_model_results.fillna(-999)
                    )
                )
                if model_has_changed_scores:
                    new_records.append(model_id)

            # Additionally, check if any existing model has scores in new columns
            if new_columns:
                for model_id in df.Model.tolist():
                    if model_id in old_df.Model.values:
                        # Check if this model has real scores in any new column
                        new_model_row = new_by_model.loc[model_id, list(new_columns)]
                        # A real score is any non-placeholder value

                        def is_not_placeholder(x: float | str) -> bool:
                            """Return whether a score contains a real value.

                            Args:
                                x:
                                    Score value to inspect.

                            Returns:
                                Whether the value is not a missing-score placeholder.
                            """
                            if pd.isna(x):
                                return False
                            return str(x).strip() not in {"-", "N/A", "?", ""}

                        has_new_scores = (
                            new_model_row.map(is_not_placeholder).any().any()
                        )  # type: ignore[attr-defined]
                        if has_new_scores and model_id not in new_records:
                            new_records.append(model_id)

            # A model entering or leaving a ranking, e.g. through an invalid result,
            # only changes the rank-score columns, which the comparison above leaves
            # out, and multilingual leaderboards have no dataset columns. Compare
            # which models have a score in the overall and per-language rank columns.
            def ranked_models(frame: pd.DataFrame, column: str) -> set[str]:
                """Return the models with a rank score in a column.

                Args:
                    frame:
                        The leaderboard.
                    column:
                        The rank-score column.

                Returns:
                    The models whose score in the column is not a placeholder.
                """
                return {
                    str(model)
                    for model, score in zip(frame["Model"], frame[column])
                    if not pd.isna(score)
                    and str(score).strip() not in {"-", "N/A", "?", ""}
                }

            for column in sorted(rank_score_columns):
                if column not in df.columns or column not in old_df.columns:
                    continue
                changed_models = ranked_models(frame=old_df, column=column) ^ (
                    ranked_models(frame=df, column=column)
                )
                new_records += [
                    model
                    for model in sorted(changed_models)
                    if model not in new_records
                ]
        elif not force:
            new_records = df.Model.tolist()

        # Determine if file should be written: schema changed, models added/removed/
        # modified, or force flag
        should_write = (
            bool(new_records)
            or schema_changed
            or force
            or not leaderboard_path.exists()
            or not simplified_leaderboard_path.exists()
        )
        if should_write and not new_records and schema_changed:
            # Schema changed but no model scores changed; still a meaningful update
            logger.info(
                f"Updated the {category!r} category of the {leaderboard_title} "
                "leaderboard with schema changes (new/removed columns)."
            )

        # Remove anchor tags from model names
        new_records = [
            re.sub(r"<a href=['\"].*?['\"]>(.*?)</a>", r"\1", model)
            for model in new_records
        ]

        if should_write:
            top_header, second_header = _create_leaderboard_headers(
                df=df, leaderboard_configs=configs
            )

            df.columns = top_header

            # Add second header as the first row
            df.loc[-1] = second_header
            df.index = df.index + 1
            df.sort_index(inplace=True)
            df = df.fillna("?")

            df.to_csv(leaderboard_path, index=False)
            df_simplified.to_csv(simplified_leaderboard_path, index=False)
            timestamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            notes = dict(annotate=dict(notes=f"Last updated: {timestamp} CET"))
            with leaderboard_path.with_suffix(".json").open(mode="w") as f:
                json.dump(notes, f, indent=2)
                f.write("\n")
            if not new_records and force:
                logger.info(
                    f"Updated the {category!r} category of the {leaderboard_title} "
                    "leaderboard with no changes."
                )
            elif include_dataset_columns:
                logger.info(
                    f"Updated the following {len(new_records):,} models in the "
                    f"{category!r} category of the {leaderboard_title} leaderboard: "
                    f"{', '.join(new_records)}"
                )
            else:
                logger.info(
                    f"Updated the {leaderboard_title} leaderboard with "
                    f"{len(new_records):,} new or modified models."
                )
        else:
            logger.info(
                f"No updates to the {category!r} category of the {leaderboard_title} "
                "leaderboard."
            )


def prepare_leaderboard_results(
    *, results: list[dict[str, t.Any]], excluded_models: Collection[str] | None = None
) -> PreparedLeaderboardResults:
    """Prepare globally selected scores and metadata for leaderboard scopes.

    Args:
        results:
            Records to use for this run: processed records, or loaded records when
            result processing is skipped.
        excluded_models (optional):
            Model exclusions for this snapshot. When omitted, read the durable
            canary exclusions without scoring evidence or prompting.

    Returns:
        A run-scoped snapshot that is unaffected by later exclusion changes.
    """
    exclusions = (
        load_canary_exclusions() if excluded_models is None else excluded_models
    )
    visible_results = filter_leaderboard_records(
        records=results, excluded_models=exclusions
    )
    standard_results = [
        record
        for record in visible_results
        if not record.get("use_bits_per_character", False)
    ]
    model_results = drop_val_duplicates(
        model_results=group_results_by_model(results=standard_results)
    )
    invalid_datasets = invalid_datasets_by_model(
        invalid_results=load_invalid_results(), model_datasets=model_results
    )
    return PreparedLeaderboardResults(
        model_results=model_results,
        metadata=extract_model_metadata(results=standard_results),
        invalid_datasets=invalid_datasets,
    )
