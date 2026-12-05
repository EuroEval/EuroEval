"""Generate all leaderboards."""

import csv
import datetime as dt
import json
import logging
import subprocess
import sys
import warnings
from pathlib import Path

import click
from dotenv import load_dotenv
from tqdm.auto import tqdm
from yaml import safe_load

from euroeval.string_utils import split_model_id
from leaderboards.backup import backup_results, restore_from_backup_if_missing
from leaderboards.constants import (
    API_MODEL_PATTERNS,
    BANNED_MODEL_PATTERNS,
    BANNED_VERSIONS,
    CORE_MODELS_CONFIG,
    CORE_MODELS_STALE_DAYS,
    LEADERBOARD_CATEGORIES,
    LEADERBOARD_CONFIGS_DIR,
    LEADERBOARD_TASKS,
    MINIMUM_NUMBER_OF_MODEL_RECORDS,
    MINIMUM_VERSION,
    MODELS_PY_PATH,
    OUTPUT_DIR,
    REPO_ROOT,
    TRAINED_FROM_SCRATCH_PATTERNS,
)
from leaderboards.contamination_canary import load_canary_exclusions
from leaderboards.enums import LeaderboardCategory
from leaderboards.leaderboard_generation import (
    generate_leaderboard,
    prepare_leaderboard_results,
)
from leaderboards.leaderboard_visibility import leaderboard_should_be_shown
from leaderboards.progress import action_progress
from leaderboards.records import plain_model_id
from leaderboards.result_conflict_prompt import resolve_result_interactively
from leaderboards.result_processing import load_leaderboard_results, process_results
from leaderboards.task_metadata import (
    languages_with_official_datasets,
    task_metric_pretty_names,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
)


logger = logging.getLogger(__name__)

warnings.simplefilter(action="ignore", category=RuntimeWarning)

load_dotenv()


# Constants for leaderboard generation
@click.command()
@click.option(
    "--categories",
    "-c",
    default=LEADERBOARD_CATEGORIES,
    multiple=True,
    help=(
        "Categories to generate leaderboards for. Defaults to 'chat', "
        "'generative', and 'all_models'."
    ),
)
@click.option(
    "--force/--no-force",
    "-f",
    default=False,
    show_default=True,
    help="Force the generation of the leaderboard, even if no updates are found.",
)
@click.option(
    "--skip-core-models-check",
    is_flag=True,
    default=False,
    help=(
        "Skip the staleness prompt for the core-model list. Useful in non-"
        "interactive runs (CI, batch jobs)."
    ),
)
@click.option(
    "--skip-results-processing",
    is_flag=True,
    default=False,
    help=(
        "Skip processing evaluation results from JSONL. Assumes the results "
        "directory already contains processed results. Useful for repeated "
        "leaderboard generation when results haven't changed."
    ),
)
@click.option(
    "--upload/--no-upload",
    default=False,
    show_default=True,
    help=(
        "Whether to upload processed results to the Hugging Face results bucket. "
        "Leave disabled to process results and regenerate leaderboards locally "
        "without uploading to the shared bucket."
    ),
)
def main(
    categories: tuple[LeaderboardCategory, ...],
    force: bool,
    skip_core_models_check: bool,
    skip_results_processing: bool,
    upload: bool,
) -> None:
    """Generate all leaderboards.

    Args:
        categories (optional):
            Categories to generate leaderboards for. Defaults to 'chat',
            'generative', and 'all_models'.
        force (optional):
            Whether to force the generation of the leaderboard, even if no updates
            are found. Defaults to False.
        skip_core_models_check (optional):
            If True, skip prompting to refresh the core-model list when stale.
        skip_results_processing (optional):
            If True, skip processing evaluation results from JSONL. Assumes the
            results directory already contains processed results.
        upload (optional):
            Whether to sync processed results to the Hugging Face results
            bucket. Defaults to False.
    """
    persisted_exclusions = load_canary_exclusions()
    # If the results directory isn't populated, restore the newest backup.
    restore_from_backup_if_missing()

    if not skip_results_processing:
        processed_records = process_results(
            min_version=MINIMUM_VERSION,
            min_number_of_model_records=MINIMUM_NUMBER_OF_MODEL_RECORDS,
            banned_versions=BANNED_VERSIONS,
            banned_model_patterns=BANNED_MODEL_PATTERNS,
            api_model_patterns=API_MODEL_PATTERNS,
            trained_from_scratch_patterns=TRAINED_FROM_SCRATCH_PATTERNS,
            upload_to_bucket=upload,
            conflict_resolver=resolve_result_interactively,
            backup_offsite=False,
            persisted_exclusions=persisted_exclusions,
        )
    else:
        processed_records = load_leaderboard_results(
            backup_offsite=False, persisted_exclusions=persisted_exclusions
        )

    with action_progress(description="Preparing leaderboard result scopes"):
        # Both paths have already applied the confirmed exclusions for this run.
        prepared_results = prepare_leaderboard_results(
            results=processed_records, excluded_models=()
        )

    # Offer to refresh the core-model list if it hasn't been touched in
    # over a month. Doing this inside `generate_leaderboards` keeps it on
    # the maintainer's radar without forcing a slow re-process each time.
    if not skip_core_models_check:
        _maybe_refresh_core_models()

    language_rank_cache: dict[
        tuple[str, str, tuple[str, ...], tuple[str, ...]], dict
    ] = {}

    # Monolingual leaderboards are derived directly from the lib: one per
    # language that has at least one official leaderboard dataset.
    for language in tqdm(
        languages_with_official_datasets(), desc="Generating language leaderboards"
    ):
        generate_leaderboard(
            leaderboard_name=language,
            language_names=[language],
            categories=list(categories),
            force=force,
            language_rank_cache=language_rank_cache,
            prepared_results=prepared_results,
        )
    # Multilingual leaderboards stay yaml-configured since they encode a
    # curated grouping (e.g. Scandinavian, Slavic).
    for config_path in tqdm(
        sorted(LEADERBOARD_CONFIGS_DIR.glob("*.yaml")),
        desc="Generating configured leaderboards",
    ):
        with config_path.open(mode="r") as f:
            config = safe_load(stream=f)
        generate_leaderboard(
            leaderboard_name=config_path.stem,
            language_names=list(config["languages"]),
            categories=list(categories),
            force=force,
            language_rank_cache=language_rank_cache,
            prepared_results=prepared_results,
        )

    # Keep the frontend's task -> metric-names map in sync with euroeval.
    with action_progress(description="Finalising leaderboard manifests"):
        generate_task_metrics()

        # Keep the HF Space's model list in sync so it shows up on model cards.
        generate_model_list()

        # Let the frontend know which category tabs have ranked models, without
        # it having to load each category's leaderboard before deciding.
        generate_category_ranked()

    # Snapshot the (possibly updated) results to the backup directory,
    # rotating out oldest backups to keep total size under the cap.
    try:
        backup_results(offsite=True)
    except OSError as exc:  # pCloud unavailable / disk full / etc.
        logger.warning(f"Results backup failed: {exc}")


def _maybe_refresh_core_models() -> None:
    """Prompt the user to refresh the core-model list if it's stale.

    Reads `last_updated` from `core_models.yaml`. If it's missing or older
    than `CORE_MODELS_STALE_DAYS`, asks the user whether to invoke the
    updater now. Skipped silently when stdin isn't a TTY (CI, piped
    invocations).
    """
    if not sys.stdin.isatty():
        return
    try:
        with CORE_MODELS_CONFIG.open("r") as f:
            config = safe_load(f) or {}
    except OSError as exc:
        logger.warning(f"Core models config unreadable: {exc}")
        return

    last_updated_raw = config.get("last_updated")
    if last_updated_raw is None:
        prompt = "Core model list has never been generated. Refresh now?"
    else:
        if isinstance(last_updated_raw, dt.date):
            last = last_updated_raw
        else:
            try:
                last = dt.date.fromisoformat(str(last_updated_raw))
            except ValueError:
                logger.warning(
                    f"Cannot parse last_updated={last_updated_raw!r}; "
                    "treating as stale."
                )
                last = None
        if last is not None:
            age_days = (dt.date.today() - last).days
            if age_days < CORE_MODELS_STALE_DAYS:
                return
            prompt = f"Core model list is {age_days} days old. Refresh now?"
        else:
            prompt = "Core model list timestamp is unparseable. Refresh now?"

    if not click.confirm(prompt, default=False):
        return

    # The updater runs in a separate process and reads the stored results.
    script_path = Path(__file__).resolve().parent / "update_core_models.py"
    try:
        subprocess.run([sys.executable, str(script_path)], check=True)
    except subprocess.CalledProcessError as exc:
        logger.warning(f"update_core_models failed (exit {exc.returncode}).")


def generate_category_ranked() -> None:
    """Generate a manifest of which leaderboard categories should be shown.

    Sourced from the simplified CSVs (already filtered to ranked-only rows),
    so the frontend can determine category visibility synchronously without
    waiting on any per-leaderboard fetch.
    """
    output_path: Path = (
        REPO_ROOT / "src" / "frontend" / "generated" / "category-ranked.json"
    )
    manifest: dict[str, dict[str, bool]] = {}
    for path in sorted(OUTPUT_DIR.glob("*_simplified.csv")):
        name = path.stem.removesuffix("_simplified")  # "<leaderboard>_<category>"
        for category in LeaderboardCategory:
            suffix = f"_{category.value}"
            if not name.endswith(suffix):
                continue
            leaderboard_name = name.removesuffix(suffix)
            should_show = leaderboard_should_be_shown(simplified_csv_path=path)
            manifest.setdefault(leaderboard_name, {})[category.value] = should_show
            break

    for categories in manifest.values():
        for category in LeaderboardCategory:
            categories.setdefault(category.value, False)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open(mode="w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    logger.info(f"Wrote {output_path.relative_to(REPO_ROOT)}")


def generate_model_list() -> None:
    """Generate the models.py file for upload to the leaderboard HF Space.

    A model is included if it has a rank score on at least one monolingual
    leaderboard (i.e. results for all official non-orthogonal datasets of
    that language) and resolves to an actual HF repo/it is an open-source model.
    """
    simplified_csv_paths = (
        path
        for language in languages_with_official_datasets()
        for path in OUTPUT_DIR.glob(f"{language}_*_simplified.csv")
    )
    unique_model_ids: set[str] = set()
    for path in simplified_csv_paths:
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                if row["open"] != "✓":
                    continue
                clean_model_id = split_model_id(
                    model_id=plain_model_id(row["model"])
                ).model_id
                unique_model_ids.add(clean_model_id)

    model_ids = sorted(unique_model_ids)
    MODELS_PY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MODELS_PY_PATH.open(mode="w") as f:
        f.write('"""Auto-generated list of models in the EuroEval leaderboards."""\n\n')
        f.write("MODEL_NAMES = [\n")
        f.writelines(f'    "{model_id}",\n' for model_id in model_ids)
        f.write("]\n")
    logger.info(f"Wrote {MODELS_PY_PATH.relative_to(REPO_ROOT)}")


def generate_task_metrics() -> None:
    """Generate the task-metrics JSON file."""
    output_path: Path = (
        REPO_ROOT / "src" / "frontend" / "generated" / "task-metrics.json"
    )
    payload: dict[str, list[str]] = {}
    for task in LEADERBOARD_TASKS:
        primary, secondary = task_metric_pretty_names(task)
        payload[task] = [primary] + ([secondary] if secondary is not None else [])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open(mode="w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
    logger.info(f"Wrote {output_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
