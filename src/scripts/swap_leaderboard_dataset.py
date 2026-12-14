r"""Replace an official leaderboard dataset with a new one, end to end.

When a new dataset should take over a task slot on a language's leaderboard
from the current official one, four things have to happen:

1. **Sync results.** Download relevant result files from the HF bucket and
   consolidate into ``new_results.jsonl`` so already-completed evaluations are
   detected and skipped. This is read-only for the bucket.
2. **Evaluate.** Every model that currently holds a full rank score on the
   affected leaderboard(s) must be evaluated on the new (still unofficial)
   dataset -- mirroring exactly how each model appears on the leaderboard
   (validation vs test split, zero-shot vs few-shot). This runs *before* the
   official flags are flipped, so the live leaderboard stays intact while the
   data is gathered.
3. **Swap the configs.** The outgoing dataset is demoted to unofficial and the
   incoming one promoted to official, in both the ``euroeval`` dataset configs
   and the frontend dataset documentation, keeping the official-first grouping
   each file uses.
4. **Open a PR** with the config/doc changes.

Everything happens on a dedicated branch -- ``--branch`` is required and may
not be the default branch.

Invoke as::

    uv run src/scripts/swap_leaderboard_dataset.py \\
        --old-dataset scala-da --new-dataset dala --branch swap-scala-dala

Required env vars (open-weight models)
--------------------------------------
HF_TOKEN          Resolved via :func:`evaluation_common.resolve_hf_token`.

Required env vars (API models, only with --include-api)
-------------------------------------------------------
OPENAI_API_KEY / ANTHROPIC_API_KEY / GEMINI_API_KEY / XAI_API_KEY / MISTRAL_API_KEY
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import tempfile
import typing as t
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import click
from huggingface_hub import BucketFile, HfApi
from tqdm.auto import tqdm

from euroeval.constants import ORTHOGONAL_TASKS
from euroeval.data_models import DatasetConfig
from euroeval.dataset_configs import get_all_dataset_configs
from euroeval.jsonl_io import parse_jsonl_lines
from euroeval.languages import get_all_languages
from leaderboards.bucket_sync import merge_results, upload_results_to_bucket
from leaderboards.constants import (
    DEFAULT_GPU_MEMORY_UTILIZATION,
    LEADERBOARD_CATEGORIES,
    NEW_RESULTS_PATH,
    RESULTS_DIR,
)
from leaderboards.enums import LeaderboardCategory
from leaderboards.evaluation_common import (
    PROVIDERS,
    PROVIDERS_BY_NAME,
    gpu_total_memory_bytes,
    model_fits_locally,
    provider_for_model_id,
    resolve_hf_token,
    run_euroeval,
)
from leaderboards.jsonl_io import (
    load_records_from_jsonl_files,
    load_records_from_result_tree,
)
from leaderboards.records import (
    get_bool_field,
    get_dataset,
    plain_model_id,
    strip_anchor,
    strip_note_item,
)
from leaderboards.result_identity import normalise_bool_value
from leaderboards.task_metadata import (
    category_includes_task,
    official_datasets_for_language,
)

HF_RESULTS_BUCKET = "EuroEval/results"

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger("swap_leaderboard_dataset")

REPO_ROOT = Path(__file__).resolve().parents[2]
HF_RESULTS_BUCKET = "EuroEval/results"
EUROEVAL_BENCHMARK_RESULTS_PATH = REPO_ROOT / "euroeval_benchmark_results.jsonl"
DATASET_CONFIG_DIR = REPO_ROOT / "src" / "euroeval" / "dataset_configs"
DATASET_DOC_DIR = REPO_ROOT / "src" / "frontend" / "md" / "datasets"
UNOFFICIAL_MARKER = "# Unofficial datasets ###"
UNOFFICIAL_LINE_RE = re.compile(r"^\s*unofficial\s*=\s*True\s*,\s*$")
DOC_UNOFFICIAL_PREFIX = "Unofficial: "


@click.command()
@click.option(
    "--old-dataset",
    "old_dataset",
    default=None,
    help="The official dataset being replaced (demoted to unofficial). Required "
    "for replacement scenarios; use --add-only to add without replacing.",
)
@click.option(
    "--new-dataset",
    "new_datasets",
    multiple=True,
    required=True,
    help="Unofficial candidate dataset(s) being promoted to official. Can be "
    "specified multiple times to evaluate all models on multiple new datasets.",
)
@click.option(
    "--add-only/--no-add-only",
    "add_only",
    is_flag=True,
    default=False,
    help="Add new dataset(s) without replacing an existing official dataset. "
    "Mutually exclusive with --old-dataset.",
)
@click.option(
    "--branch",
    type=click.STRING,
    default=None,
    help="Branch to do the work on. May not be the default branch (e.g. main). "
    "Defaults to 'feat/replace-<old-dataset>-with-<new-dataset>.'",
)
@click.option(
    "--include-api/--no-include-api",
    is_flag=True,
    default=False,
    help="Opt in to evaluating API models. Without it they are skipped, so a "
    "plain run never spends money.",
)
@click.option(
    "--generative-only/--no-generative-only",
    is_flag=True,
    default=False,
    help="Only evaluate rows whose mirrored leaderboard config is generative. "
    "Useful for add-only generative datasets where encoder rows cannot run.",
)
@click.option(
    "--api-providers",
    default=None,
    help="Comma-separated provider names to run "
    "(openai, anthropic, google, xai, mistral). "
    "Requires --include-api.",
)
@click.option(
    "--gpu-memory-utilization",
    "gpu_memory_utilization",
    type=click.FloatRange(min=0.0, max=1.0, min_open=True),
    default=None,
    help="vLLM GPU memory utilization fraction (0.0-1.0) the fit pre-check budgets "
    f"against. When omitted, defaults to {DEFAULT_GPU_MEMORY_UTILIZATION}.",
)
@click.option(
    "--skip-eval/--no-skip-eval",
    is_flag=True,
    default=False,
    help="Skip the evaluation phase and only perform the config/doc swap (useful "
    "when the evaluations already ran).",
)
@click.option(
    "--allow-eval-failures/--no-allow-eval-failures",
    "allow_eval_failures",
    is_flag=True,
    default=False,
    help="Proceed with the officiality swap even when some evaluations failed or "
    "produced no result. By default the swap is aborted so the leaderboard never "
    "shows a ranked model with no score on the new official dataset.",
)
@click.option(
    "--pr/--no-pr",
    is_flag=True,
    default=True,
    help="After swapping, commit and push the branch and open a pull request. This "
    "requires the `gh` CLI to be installed.",
)
@click.option(
    "--reviewer",
    "reviewer",
    default="saattrupdan",
    help="GitHub username to request as reviewer. Default is saattrupdan.",
)
@click.option(
    "--force/--no-force",
    is_flag=True,
    default=False,
    help="Re-run even (model, language) pairs that already have a new-dataset "
    "result line.",
)
@click.option(
    "--dry-run/--no-dry-run",
    is_flag=True,
    default=False,
    help="Print the planned evaluations and file edits without running or "
    "modifying anything.",
)
def main(
    old_dataset: str | None,
    new_datasets: tuple[str, ...],
    branch: str | None,
    add_only: bool,
    include_api: bool,
    generative_only: bool,
    api_providers: str | None,
    gpu_memory_utilization: float | None,
    skip_eval: bool,
    allow_eval_failures: bool,
    pr: bool,
    reviewer: str,
    force: bool,
    dry_run: bool,
) -> None:
    """Replace an official leaderboard dataset with one or more new ones.

    Args:
        old_dataset:
            Dataset id being replaced, or None when adding datasets.
        new_datasets:
            Dataset ids to promote to official.
        branch (optional):
            Branch for the changes. Defaults to a generated branch name.
        add_only:
            Whether to add datasets without replacing one.
        include_api:
            Whether API models may be evaluated.
        generative_only:
            Whether to evaluate only generative leaderboard rows.
        api_providers (optional):
            Comma-separated API provider names to evaluate.
        gpu_memory_utilization (optional):
            GPU memory fraction used by the fit pre-check.
        skip_eval:
            Whether to skip evaluations.
        allow_eval_failures:
            Whether to proceed with the swap after evaluation failures.
        pr:
            Whether to commit, push, and open a pull request.
        reviewer:
            GitHub username to request as reviewer.
        force:
            Whether to re-run pairs that already have results.
        dry_run:
            Whether to report planned work without changing files or running
            evaluations.

    Raises:
        ClickException:
            If --api-providers is set without --include-api, if --pr is set without
            --reviewer, if --old-dataset and --add-only are both set or both unset,
            or when evaluations failed or produced no result and
            --allow-eval-failures is not passed.
    """
    # Validation checks
    if api_providers and not include_api:
        raise click.ClickException(
            "--api-providers requires --include-api; pass both or neither."
        )
    if add_only and old_dataset:
        raise click.ClickException(
            "--add-only and --old-dataset are mutually exclusive; use one or the other."
        )
    if not add_only and not old_dataset:
        raise click.ClickException(
            "Either --old-dataset (for replacement) or --add-only (for addition) "
            "must be provided."
        )
    old_config, new_configs = validate_datasets(
        old_dataset=old_dataset, new_datasets=new_datasets
    )
    if branch is None:
        if add_only:
            branch = f"feat/add-{'-'.join(new_datasets)}"
        else:
            branch = f"feat/replace-{old_dataset}-with-{'-'.join(new_datasets)}"
    validate_branch(branch=branch)
    if pr:
        validate_gh_installed()

    target_codes = resolve_languages(old_config=old_config, new_configs=new_configs)
    new_dataset_ids = tuple(c.name for c in new_configs)
    if old_dataset:
        logger.info(
            f"Swap {old_dataset!r} -> {new_dataset_ids!r} "
            f"(task {old_config.task.name!r}) on language(s): "
            f"{', '.join(sorted(target_codes))}."
        )
    else:
        logger.info(
            f"Add {new_dataset_ids!r} (task {new_configs[0].task.name!r}) "
            f"on language(s): {', '.join(sorted(target_codes))}."
        )

    if not dry_run:
        checkout_branch(branch=branch)
        # Sync latest results from bucket to avoid re-running evaluations
        sync_results_from_bucket(
            old_dataset=old_dataset,
            new_datasets=new_datasets,
            swapped_task=old_config.task.name
            if old_config
            else new_configs[0].task.name,
            target_codes=target_codes,
        )

    eval_failures: list[str] = []
    if skip_eval:
        logger.info("--skip-eval set; skipping the evaluation phase.")
    else:
        eval_failures = run_evaluations(
            old_dataset=old_dataset,
            new_datasets=new_datasets,
            swapped_task=old_config.task.name
            if old_config
            else new_configs[0].task.name,
            target_codes=target_codes,
            include_api=include_api,
            generative_only=generative_only,
            api_providers_arg=api_providers,
            gpu_memory_utilization=gpu_memory_utilization,
            force=force,
            dry_run=dry_run,
        )
        if not dry_run:
            upload_results_to_bucket(results_file=EUROEVAL_BENCHMARK_RESULTS_PATH)

    if eval_failures and not allow_eval_failures and not dry_run:
        raise click.ClickException(
            f"{len(eval_failures)} evaluation(s) failed or produced no result, so "
            "refusing to flip dataset officiality (the leaderboard would otherwise "
            "show ranked models with no score on the new official dataset). Re-run to "
            "retry the failures, or pass --allow-eval-failures to swap anyway. "
            f"Failed: {', '.join(eval_failures)}."
        )

    changed = apply_swap(
        old_dataset=old_dataset, new_datasets=new_datasets, dry_run=dry_run
    )

    if dry_run:
        logger.info("Dry run complete; no evaluations ran and no files changed.")
        return

    if pr:
        open_pull_request(
            old_dataset=old_dataset,
            new_datasets=new_datasets,
            branch=branch,
            changed_paths=changed,
            reviewer=reviewer,
        )
    else:
        logger.info(
            "Swap complete on branch %r. Re-run with --pr to open a pull request, "
            "or commit the changes manually.",
            branch,
        )


# --------------------------------------------------------------------------- #
# Config + documentation swap
# --------------------------------------------------------------------------- #
def apply_swap(
    old_dataset: str | None, new_datasets: tuple[str, ...], dry_run: bool
) -> list[Path]:
    """Swap officiality in the dataset configs and the frontend docs.

    Args:
        old_dataset:
            The dataset to demote to unofficial, or None if just adding.
        new_datasets:
            The datasets to promote to official.
        dry_run:
            When True, log the files that would change without editing them.

    Returns:
        The paths that were (or would be) modified.

    Raises:
        click.ClickException:
            When the dataset configs cannot be fetched.
    """
    changed: list[Path] = []
    # Promote all new datasets to official
    for dataset_id in new_datasets:
        config_path = find_config_file(dataset_id=dataset_id)
        changed.append(config_path)
        if not dry_run:
            set_config_officiality(
                path=config_path, dataset_id=dataset_id, official=True
            )
        for doc_path in find_doc_files(dataset_id=dataset_id):
            changed.append(doc_path)
            if not dry_run:
                set_doc_officiality(path=doc_path, dataset_id=dataset_id, official=True)
    # Demote old dataset to unofficial if present
    if old_dataset:
        config_path = find_config_file(dataset_id=old_dataset)
        changed.append(config_path)
        if not dry_run:
            set_config_officiality(
                path=config_path, dataset_id=old_dataset, official=False
            )
        for doc_path in find_doc_files(dataset_id=old_dataset):
            changed.append(doc_path)
            if not dry_run:
                set_doc_officiality(
                    path=doc_path, dataset_id=old_dataset, official=False
                )
    unique = sorted({path for path in changed}, key=str)
    verb = "Would edit" if dry_run else "Edited"
    for path in unique:
        logger.info(f"{verb} {path.relative_to(REPO_ROOT)}.")

    # Update CHANGELOG.md
    if not dry_run:
        changelog_path = REPO_ROOT / "CHANGELOG.md"
        old_config = dataset_config(dataset_id=old_dataset) if old_dataset else None
        new_configs = []
        for ds_id in new_datasets:
            config = dataset_config(dataset_id=ds_id)
            if config is None:
                raise click.ClickException(
                    f"Could not fetch dataset config for {ds_id!r}."
                )
            new_configs.append(config)
        _update_changelog(
            changelog_path=changelog_path,
            old_dataset=old_dataset,
            new_datasets=new_datasets,
            old_config=old_config,
            new_configs=new_configs,
        )
        changed.append(changelog_path)
        logger.info(f"Edited {changelog_path.relative_to(REPO_ROOT)}.")

        # Also track dataset_split_sizes.json if it has been modified
        split_sizes_path = (
            REPO_ROOT / "src" / "leaderboards" / "dataset_split_sizes.json"
        )
        if split_sizes_path.exists():
            diff_result = _git(
                "diff", "--quiet", "--", str(split_sizes_path), check=False
            )
            if diff_result.returncode != 0:
                # File has modifications
                changed.append(split_sizes_path)
                logger.info(
                    f"Tracked {split_sizes_path.relative_to(REPO_ROOT)} (modified)."
                )

    return sorted({path for path in changed}, key=str)


def _git(
    *args: str, check: bool = True, capture: bool = False
) -> subprocess.CompletedProcess[str]:
    """Run a git command in the repo root.

    Args:
        args:
            The git subcommand and arguments.
        check (optional):
            Whether to raise on a non-zero exit. Defaults to True.
        capture (optional):
            Whether to capture stdout/stderr. Defaults to False.

    Returns:
        The completed process.
    """
    return _run(["git", *args], check=check, capture=capture)


def _run(
    cmd: list[str], check: bool, capture: bool
) -> subprocess.CompletedProcess[str]:
    """Run a subprocess in the repo root.

    Args:
        cmd:
            The command and arguments.
        check:
            Whether to raise on a non-zero exit.
        capture:
            Whether to capture stdout/stderr.

    Returns:
        The completed process.

    Raises:
        click.ClickException:
            When ``check`` is True and the command fails.
    """
    result = subprocess.run(
        cmd, cwd=REPO_ROOT, capture_output=capture, text=True, check=False
    )
    if check and result.returncode != 0:
        detail = result.stderr.strip() if capture and result.stderr else ""
        raise click.ClickException(
            f"Command failed ({' '.join(cmd)}): exit {result.returncode}. {detail}"
        )
    return result


def _update_changelog(
    changelog_path: Path,
    old_dataset: str | None,
    new_datasets: tuple[str, ...],
    old_config: DatasetConfig | None,
    new_configs: list[DatasetConfig],
) -> None:
    """Add a changelog entry for the dataset swap under [Unreleased] -> Changed.

    Args:
        changelog_path:
            Path to CHANGELOG.md.
        old_dataset:
            The dataset being demoted to unofficial, or None if just adding.
        new_datasets:
            The datasets being promoted to official.
        old_config:
            DatasetConfig for the old dataset, or None if just adding.
        new_configs:
            DatasetConfigs for the new datasets.

    Raises:
        ValueError:
            When the '### Changed' section under '## [Unreleased]' is not found.
    """
    lines = changelog_path.read_text(encoding="utf-8").split("\n")

    # Find the "### Changed" section under "## [Unreleased]"
    unreleased_idx: int | None = None
    changed_idx: int | None = None
    next_section_idx: int | None = None

    for i, line in enumerate(lines):
        if line.strip() == "## [Unreleased]":
            unreleased_idx = i
        elif unreleased_idx is not None and line.strip() == "### Changed":
            changed_idx = i
        elif changed_idx is not None and line.startswith("## "):
            next_section_idx = i
            break

    if changed_idx is None or next_section_idx is None:
        raise ValueError(
            "Could not find '### Changed' section under '## [Unreleased]' in "
            "CHANGELOG.md"
        )

    # Build the changelog entry
    if old_config:
        lang_list = ", ".join(sorted([lang.name for lang in old_config.languages]))
        new_ds_str = ", ".join(f"`{ds}`" for ds in new_datasets)
        entry = (
            f"- Swapped official dataset for {lang_list}:\n  "
            f"`{old_dataset}` → {new_ds_str}."
        )
    else:
        lang_list = ", ".join(
            sorted(
                set(
                    lang.name
                    for new_config in new_configs
                    for lang in new_config.languages
                )
            )
        )
        new_ds_str = ", ".join(f"`{ds}`" for ds in new_datasets)
        entry = f"- Added official datasets for {lang_list}: {new_ds_str}."

    # Insert a blank line after "### Changed", then the entry
    lines.insert(changed_idx + 1, "")
    lines.insert(changed_idx + 2, entry)
    changelog_path.write_text("\n".join(lines), encoding="utf-8")


def dataset_config(dataset_id: str) -> DatasetConfig | None:
    """Return the :class:`DatasetConfig` for a dataset id, or None if unknown.

    Args:
        dataset_id:
            The dataset id to look up.

    Returns:
        The matching config, or None when unknown.
    """
    configs = get_all_dataset_configs(
        custom_datasets_file=Path(""),
        dataset_ids=[dataset_id],
        api_key=None,
        cache_dir=Path(".cache"),
        trust_remote_code=False,
        run_with_cli=False,
    )
    return configs.get(dataset_id)


def find_config_file(dataset_id: str) -> Path:
    """Return the dataset-config file that defines ``dataset_id``.

    Args:
        dataset_id:
            The dataset id to locate.

    Returns:
        The path to the ``dataset_configs/<lang>.py`` file.

    Raises:
        click.ClickException:
            When no config file references the dataset id.
    """
    needle = re.compile(rf'name\s*=\s*"{re.escape(dataset_id)}"')
    for path in sorted(DATASET_CONFIG_DIR.glob("*.py")):
        if needle.search(path.read_text(encoding="utf-8")):
            return path
    raise click.ClickException(
        f"Could not find a dataset config defining {dataset_id!r}."
    )


def find_doc_files(dataset_id: str) -> list[Path]:
    """Return the dataset-doc files that document ``dataset_id``.

    Each dataset's section ends with ``euroeval ... --dataset <id>``; that is a
    reliable anchor regardless of the section's human-readable heading.

    Args:
        dataset_id:
            The dataset id to locate.

    Returns:
        The matching doc paths (possibly several for multilingual datasets).

    Raises:
        click.ClickException:
            When no doc file references the dataset id.
    """
    needle = re.compile(rf"--dataset {re.escape(dataset_id)}\b")
    matches = [
        path
        for path in sorted(DATASET_DOC_DIR.glob("*.md"))
        if needle.search(path.read_text(encoding="utf-8"))
    ]
    if not matches:
        raise click.ClickException(
            f"Could not find dataset documentation for {dataset_id!r}."
        )
    return matches


def set_config_officiality(path: Path, dataset_id: str, official: bool) -> None:
    """Flip a dataset's officiality in a config file and reposition its block.

    Adds/removes the ``unofficial=True`` line and moves the ``DatasetConfig``
    block into the official section (just before the unofficial marker) or the
    unofficial section (just after it), keeping the file's grouping.

    Args:
        path:
            The config file to edit.
        dataset_id:
            The dataset id whose block to move.
        official:
            True to make it official, False to make it unofficial.
    """
    lines = path.read_text(encoding="utf-8").split("\n")
    start, end = _config_block_span(lines=lines, dataset_id=dataset_id, path=path)
    block = lines[start : end + 1]
    if official:
        block = [line for line in block if not UNOFFICIAL_LINE_RE.match(line)]
    elif not any(UNOFFICIAL_LINE_RE.match(line) for line in block):
        block = block[:-1] + ["    unofficial=True,", block[-1]]

    # Drop the block and exactly one adjacent blank line to keep spacing tidy.
    del lines[start : end + 1]
    if start < len(lines) and lines[start].strip() == "":
        del lines[start]
    elif start > 0 and lines[start - 1].strip() == "":
        del lines[start - 1]

    marker = _marker_index(lines=lines, path=path)
    if official:
        insert_at = marker
    else:
        insert_at = marker + 1
        if insert_at < len(lines) and lines[insert_at].strip() == "":
            insert_at += 1
    lines[insert_at:insert_at] = block + [""]
    path.write_text("\n".join(lines), encoding="utf-8")


def _config_block_span(
    lines: list[str], dataset_id: str, path: Path
) -> tuple[int, int]:
    """Return the inclusive ``(start, end)`` line span of a config block.

    Args:
        lines:
            The config file's lines.
        dataset_id:
            The dataset id whose block to find.
        path:
            The file (for error messages).

    Returns:
        The start (``NAME = DatasetConfig(``) and end (``)``) indices.

    Raises:
        click.ClickException:
            When the block can't be delimited.
    """
    name_re = re.compile(rf'name\s*=\s*"{re.escape(dataset_id)}"')
    name_idx = next((i for i, line in enumerate(lines) if name_re.search(line)), None)
    if name_idx is None:
        raise click.ClickException(f"{dataset_id!r} not found in {path}.")
    start = name_idx
    while start >= 0 and not lines[start].rstrip().endswith("DatasetConfig("):
        start -= 1
    end = name_idx
    while end < len(lines) and lines[end].strip() != ")":
        end += 1
    if start < 0 or end >= len(lines):
        raise click.ClickException(f"Could not delimit {dataset_id!r} block in {path}.")
    return start, end


def _marker_index(lines: list[str], path: Path) -> int:
    """Return the index of the unofficial-section marker comment.

    Args:
        lines:
            The config file's lines.
        path:
            The file (for error messages).

    Returns:
        The marker line index.

    Raises:
        click.ClickException:
            When the marker is absent.
    """
    for i, line in enumerate(lines):
        if line.strip() == UNOFFICIAL_MARKER:
            return i
    raise click.ClickException(f"No {UNOFFICIAL_MARKER!r} marker in {path}.")


def set_doc_officiality(path: Path, dataset_id: str, official: bool) -> None:
    """Flip a dataset's ``Unofficial:`` heading prefix and reorder its section.

    Within the dataset's ``## Task`` section, official subsections (those
    without the ``Unofficial:`` prefix) are kept before unofficial ones; after
    flipping the heading the task section is stably re-partitioned so the
    promoted dataset moves up and the demoted one moves down.

    Args:
        path:
            The doc file to edit.
        dataset_id:
            The dataset id whose section to flip.
        official:
            True to drop the ``Unofficial:`` prefix, False to add it.
    """
    lines = path.read_text(encoding="utf-8").split("\n")
    heading_idx = _doc_heading_index(lines=lines, dataset_id=dataset_id, path=path)
    lines[heading_idx] = _flip_heading(heading=lines[heading_idx], official=official)

    task_start, task_end = _doc_task_span(lines=lines, heading_idx=heading_idx)
    reordered = _partition_doc_subsections(section=lines[task_start:task_end])
    lines[task_start:task_end] = reordered
    path.write_text("\n".join(lines), encoding="utf-8")


def _doc_heading_index(lines: list[str], dataset_id: str, path: Path) -> int:
    """Return the ``### ...`` heading index for a dataset's doc section.

    The section is the one whose body contains ``--dataset <id>``.

    Args:
        lines:
            The doc file's lines.
        dataset_id:
            The dataset id to find.
        path:
            The file (for error messages).

    Returns:
        The heading line index.

    Raises:
        click.ClickException:
            When the section can't be found.
    """
    anchor = re.compile(rf"--dataset {re.escape(dataset_id)}\b")
    anchor_idx = next((i for i, line in enumerate(lines) if anchor.search(line)), None)
    if anchor_idx is None:
        raise click.ClickException(f"{dataset_id!r} not documented in {path}.")
    for i in range(anchor_idx, -1, -1):
        if lines[i].startswith("### "):
            return i
    raise click.ClickException(f"No '### ' heading above {dataset_id!r} in {path}.")


def _doc_task_span(lines: list[str], heading_idx: int) -> tuple[int, int]:
    """Return the ``[start, end)`` line span of the enclosing ``## Task`` section.

    The span starts at the first ``### `` subsection under the task heading and
    ends before the next ``## `` heading (or end of file), so the task's intro
    lines are left in place.

    Args:
        lines:
            The doc file's lines.
        heading_idx:
            The ``### `` heading index of the dataset's subsection.

    Returns:
        The ``(start, end)`` span covering the task's ``### `` subsections.
    """
    task_idx = heading_idx
    while task_idx >= 0 and not lines[task_idx].startswith("## "):
        task_idx -= 1
    start = task_idx + 1
    while start < len(lines) and not lines[start].startswith("### "):
        start += 1
    end = start
    while end < len(lines) and not lines[end].startswith("## "):
        end += 1
    return start, end


def _flip_heading(heading: str, official: bool) -> str:
    """Add or remove the ``Unofficial:`` prefix on a ``### `` heading.

    Args:
        heading:
            The heading line (``### Title`` or ``### Unofficial: Title``).
        official:
            True to drop the prefix, False to add it.

    Returns:
        The updated heading line.
    """
    title = heading[len("### ") :]
    has_prefix = title.startswith(DOC_UNOFFICIAL_PREFIX)
    if official and has_prefix:
        title = title[len(DOC_UNOFFICIAL_PREFIX) :]
    elif not official and not has_prefix:
        title = f"{DOC_UNOFFICIAL_PREFIX}{title}"
    return f"### {title}"


def _partition_doc_subsections(section: list[str]) -> list[str]:
    """Stably reorder a task section's ``### `` subsections official-first.

    Args:
        section:
            The lines of a task section, beginning at its first ``### ``
            subsection.

    Returns:
        The lines with official subsections (no ``Unofficial:`` prefix) kept in
        order first, then the unofficial ones.
    """
    subsections: list[list[str]] = []
    current: list[str] = []
    for line in section:
        if line.startswith("### ") and current:
            subsections.append(current)
            current = []
        current.append(line)
    if current:
        subsections.append(current)

    official = [
        sub
        for sub in subsections
        if not sub[0].startswith(f"### {DOC_UNOFFICIAL_PREFIX}")
    ]
    unofficial = [
        sub for sub in subsections if sub[0].startswith(f"### {DOC_UNOFFICIAL_PREFIX}")
    ]
    result: list[str] = []
    for sub in official + unofficial:
        result.extend(sub)
    return result


def checkout_branch(branch: str) -> None:
    """Check out ``branch``, creating it if it doesn't exist.

    Args:
        branch:
            The branch to switch to.
    """
    existing = _git("rev-parse", "--verify", branch, check=False, capture=True)
    if existing.returncode == 0:
        _git("checkout", branch)
    else:
        _git("checkout", "-b", branch)
    logger.info(f"On branch {branch!r}.")


def open_pull_request(
    old_dataset: str | None,
    new_datasets: tuple[str, ...],
    branch: str,
    changed_paths: list[Path],
    reviewer: str = "saattrupdan",
) -> None:
    """Commit the swap, push the branch, and open a pull request.

    Assigns the logged-in GitHub user, requests a reviewer, and best-effort
    requests a Copilot review. CODEOWNERS are assigned automatically by GitHub.

    Args:
        old_dataset:
            The demoted dataset id, or None if just adding.
        new_datasets:
            The promoted dataset ids.
        branch:
            The branch to push.
        changed_paths:
            The files that were changed (staged explicitly).
        reviewer (optional):
            GitHub username to request as reviewer. Defaults to ``saattrupdan``.
    """
    for path in changed_paths:
        _git("add", str(path))

    # Check if there are any actual changes to commit
    diff_result = _git("diff", "--cached", "--quiet", check=False)
    if diff_result.returncode == 0:
        logger.info("No changes to commit; skipping PR creation.")
        return

    if old_dataset:
        title = (
            f"feat: swap official dataset {old_dataset} -> {', '.join(new_datasets)}"
        )
    else:
        title = f"feat: add official datasets {', '.join(new_datasets)}"
    body = _pr_body(old_dataset=old_dataset, new_datasets=new_datasets)
    _git("commit", "-m", title, "-m", body)
    _git("push", "--set-upstream", "origin", branch)

    _gh(
        "pr",
        "create",
        "--title",
        title,
        "--body",
        body,
        "--assignee",
        "@me",
        "--reviewer",
        reviewer,
    )
    _request_copilot_review()
    logger.info("Opened pull request.")


def _gh(
    *args: str, check: bool = True, capture: bool = False
) -> subprocess.CompletedProcess[str]:
    """Run a ``gh`` command in the repo root.

    Args:
        args:
            The gh subcommand and arguments.
        check (optional):
            Whether to raise on a non-zero exit. Defaults to True.
        capture (optional):
            Whether to capture stdout/stderr. Defaults to False.

    Returns:
        The completed process.
    """
    return _run(["gh", *args], check=check, capture=capture)


def _pr_body(old_dataset: str | None, new_datasets: tuple[str, ...]) -> str:
    """Return the standard PR description for a dataset swap.

    Args:
        old_dataset:
            The demoted dataset id, or None if just adding.
        new_datasets:
            The promoted dataset ids.

    Returns:
        The markdown PR body.
    """
    new_ds_str = ", ".join(f"`{ds}`" for ds in new_datasets)
    if old_dataset:
        return (
            f"Swaps the official dataset `{old_dataset}` for {new_ds_str}.\n\n"
            "## What\n\n"
            f"- Every model with a rank score on the affected leaderboard(s) was "
            f"evaluated on {new_ds_str}, mirroring how each appears on the "
            "leaderboard (validation/test split and zero-/few-shot).\n"
            f"- `{old_dataset}` is demoted to unofficial and {new_ds_str} "
            "promoted to official in the dataset configs and the dataset "
            "documentation, keeping each file's official-first grouping.\n\n"
            "The leaderboards will pick up the change on the next regeneration."
        )
    else:
        return (
            f"Adds {new_ds_str} as official dataset(s).\n\n"
            "## What\n\n"
            f"- Every model with a rank score on the affected leaderboard(s) was "
            f"evaluated on {new_ds_str}, mirroring how each appears on the "
            "leaderboard (validation/test split and zero-/few-shot).\n"
            f"- {new_ds_str} promoted to official in the dataset configs "
            "and the dataset documentation, keeping each file's official-first "
            "grouping.\n\n"
            "The leaderboards will pick up the change on the next regeneration."
        )


def _request_copilot_review() -> None:
    """Best-effort request a Copilot review on the current branch's PR."""
    result = _gh(
        "pr",
        "edit",
        "--add-reviewer",
        "copilot-pull-request-reviewer[bot]",
        check=False,
        capture=True,
    )
    if result.returncode != 0:
        logger.info(
            "Could not explicitly request a Copilot review (it may still run "
            "automatically): %s",
            result.stderr.strip(),
        )


def resolve_languages(
    old_config: DatasetConfig | None, new_configs: list[DatasetConfig]
) -> set[str]:
    """Resolve the language codes whose leaderboards are affected.

    Args:
        old_config:
            The outgoing dataset config, or None when adding new datasets.
        new_configs:
            The incoming dataset configs.

    Returns:
        The language codes to operate on.

    Raises:
        click.ClickException:
            When no languages remain after intersecting the datasets.
    """
    if old_config is not None:
        # Intersect old dataset languages with all new datasets
        old_codes = {language.code for language in old_config.languages}
        new_codes: set[str] = set()
        for new_config in new_configs:
            new_codes |= {language.code for language in new_config.languages}
        target = old_codes & new_codes
    else:
        # Union of all new dataset languages
        target = set()
        for new_config in new_configs:
            target |= {language.code for language in new_config.languages}

    if not target:
        raise click.ClickException("The datasets share no languages.")
    return target


def run_evaluations(
    old_dataset: str | None,
    new_datasets: tuple[str, ...],
    swapped_task: str,
    target_codes: set[str],
    include_api: bool,
    generative_only: bool,
    api_providers_arg: str | None,
    gpu_memory_utilization: float | None,
    force: bool,
    dry_run: bool,
) -> list[str]:
    """Evaluate every ranked model on the new dataset(s), mirroring their setup.

    Args:
        old_dataset:
            The outgoing dataset (defines the ranked-model set), or None when adding.
        new_datasets:
            The datasets to evaluate on.
        swapped_task:
            The task the datasets belong to.
        target_codes:
            The affected language codes.
        include_api:
            Whether to evaluate API models.
        generative_only:
            Whether to skip mirrored leaderboard configs that are not generative.
        api_providers_arg:
            Optional comma-separated provider filter.
        gpu_memory_utilization:
            vLLM GPU memory utilization fraction, or None for the default.
        force:
            When True, re-run pairs already holding a new-dataset result.
        dry_run:
            When True, print the plan without running.

    Returns:
        The list of failed job descriptions (empty on dry-run).
    """
    corpus = load_corpus()
    ranked = ranked_model_language_pairs(
        old_dataset=old_dataset,
        new_datasets=new_datasets,
        swapped_task=swapped_task,
        language_codes=target_codes,
        datasets_by_language=corpus.datasets_by_language,
    )
    logger.debug(f"Found {len(ranked)} ranked (model, language) pair(s).")

    ranked_api = sorted({m for m, _ in ranked if m in corpus.api_model_ids})
    present_providers = {
        provider.name
        for model_id in ranked_api
        if (provider := provider_for_model_id(model_id=model_id, providers=PROVIDERS))
        is not None
    }
    selected_providers = resolve_api_providers(
        include_api=include_api,
        api_providers_arg=api_providers_arg,
        present_providers=present_providers,
    )

    jobs, skipped_api, skipped_existing = build_eval_jobs(
        ranked=ranked,
        old_dataset=old_dataset,
        new_datasets=new_datasets,
        corpus=corpus,
        include_api=include_api,
        selected_providers=selected_providers,
        force=force,
        swapped_task=swapped_task,
        language_codes=target_codes,
        generative_only=generative_only,
    )
    logger.debug(f"Planned {len(jobs)} evaluation(s) before the size check.")
    jobs, skipped_too_large = apply_size_filter(
        jobs=jobs, gpu_memory_utilization=gpu_memory_utilization
    )
    logger.debug(f"{len(jobs)} evaluation(s) survive the size check.")

    if dry_run:
        for job in jobs:
            tag = "api" if job.is_api else "open"
            split = "test" if job.evaluate_test_split else "val"
            shots = "zero-shot" if job.zero_shot else "few-shot"
            click.echo(
                f"[{tag}] {job.model_id} :: {job.datasets} :: "
                f"{', '.join(job.languages)} :: {split}, {shots}"
            )
        return []

    evaluated, failed = execute_jobs(
        jobs=jobs, datasets=new_datasets, gpu_memory_utilization=gpu_memory_utilization
    )
    _log_summary(
        evaluated=evaluated,
        failed=failed,
        skipped_api=skipped_api,
        skipped_existing=skipped_existing,
        skipped_too_large=skipped_too_large,
    )
    return failed


def _log_summary(
    evaluated: list[str],
    failed: list[str],
    skipped_api: list[str],
    skipped_existing: int,
    skipped_too_large: list[str],
) -> None:
    """Log a one-shot status summary after evaluation completes.

    Args:
        evaluated:
            List of model ids evaluated successfully.
        failed:
            List of model ids that failed (with exit code descriptions).
        skipped_api:
            Sorted list of API model ids skipped.
        skipped_existing:
            Count of (model, language) pairs skipped due to existing results.
        skipped_too_large:
            Sorted list of model ids dropped for exceeding GPU budget.
    """
    total_skipped = len(skipped_api) + skipped_existing + len(skipped_too_large)
    logger.info(
        f"Evaluation summary: {len(evaluated)} evaluated, {len(failed)} failed, "
        f"{total_skipped} skipped."
    )
    if failed:
        logger.info(f"  Failed ({len(failed)}): {', '.join(failed)}.")
    if skipped_api:
        logger.info(
            f"  Skipped {len(skipped_api)} API model(s) "
            f"(pass --include-api to evaluate): {', '.join(skipped_api)}."
        )
    if skipped_existing:
        logger.info(
            f"  Skipped {skipped_existing} (model, language) pair(s) "
            "already holding a result."
        )
    if skipped_too_large:
        logger.info(
            f"  Skipped {len(skipped_too_large)} model(s) "
            f"too large for the local GPU budget: {', '.join(skipped_too_large)}."
        )


# --------------------------------------------------------------------------- #
# Evaluation phase
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Job:
    """A single evaluation of one model on one or more new datasets in one language."""

    model_id: str
    datasets: tuple[str, ...]
    languages: tuple[str, ...]
    is_api: bool
    evaluate_test_split: bool
    zero_shot: bool


def apply_size_filter(
    jobs: list[Job], gpu_memory_utilization: float | None
) -> tuple[list[Job], list[str]]:
    """Drop open-weight jobs whose model can't fit the local GPU budget.

    Budgets against ``gpu_memory_utilization * total GPU memory`` (matching
    ``process_evaluation_queue.py``) rather than the whole card, so a model
    whose weights fit but whose KV cache does not is dropped up front. API jobs
    and un-measurable models pass through.

    Args:
        jobs:
            The planned jobs.
        gpu_memory_utilization:
            The utilization fraction, or None for the default.

    Returns:
        Tuple of jobs that should still run and sorted unique list of model ids
        dropped for exceeding the GPU budget.
    """
    gpu_bytes = gpu_total_memory_bytes()
    if gpu_bytes is None:
        logger.debug("Local memory budget unknown; skipping the size pre-check.")
        return jobs, []
    utilization = (
        gpu_memory_utilization
        if gpu_memory_utilization is not None
        else DEFAULT_GPU_MEMORY_UTILIZATION
    )
    usable_bytes = int(gpu_bytes * utilization)
    logger.debug(
        f"Local memory budget: {gpu_bytes / (1024**3):.1f} GiB total, "
        f"{usable_bytes / (1024**3):.1f} GiB usable at "
        f"gpu_memory_utilization={utilization}."
    )
    sized: dict[str, bool] = {}
    kept: list[Job] = []
    too_large: list[str] = []
    for job in jobs:
        if job.is_api:
            kept.append(job)
            continue
        if job.model_id not in sized:
            fits, needed = model_fits_locally(
                model_id=job.model_id, gpu_bytes=usable_bytes
            )
            sized[job.model_id] = fits
            if not fits and needed is not None:
                logger.debug(
                    f"{job.model_id}: skipping -- needs "
                    f"~{needed / (1024**3):.1f} GiB, exceeds the usable "
                    f"{usable_bytes / (1024**3):.1f} GiB budget."
                )
                too_large.append(job.model_id)
        if sized[job.model_id]:
            kept.append(job)
    return kept, sorted(too_large)


def _required_dataset_sets(
    by_task: t.Mapping[str, list[str]],
    affected_categories: list[LeaderboardCategory],
    old_dataset: str | None,
    new_datasets: tuple[str, ...],
) -> list[set[str]]:
    """Return the non-empty required dataset sets for each category.

    Args:
        by_task: Official datasets grouped by task.
        affected_categories: Leaderboard categories affected by the task swap.
        old_dataset: The outgoing dataset to restore to each requirement, if any.
        new_datasets: Incoming datasets to exclude from prerequisites.

    Returns:
        Required datasets, keeping each category's alternatives separate.
    """
    required_sets: list[set[str]] = []
    for category in affected_categories:
        required = {
            dataset
            for task, task_datasets in by_task.items()
            if task not in ORTHOGONAL_TASKS
            and category_includes_task(category=category, task=task)
            for dataset in task_datasets
        }
        for new_dataset in new_datasets:
            required.discard(new_dataset)
        if old_dataset:
            required.add(old_dataset)
        if required:
            required_sets.append(required)
    return required_sets


def execute_jobs(
    jobs: list[Job], datasets: tuple[str, ...], gpu_memory_utilization: float | None
) -> tuple[list[str], list[str]]:
    """Run each evaluation in sequence via the shared euroeval runner.

    Args:
        jobs:
            The jobs to run.
        datasets:
            The new dataset ids to evaluate on.
        gpu_memory_utilization:
            The utilization fraction to pass to euroeval, or None.

    Returns:
        Tuple of model ids evaluated successfully and model ids that failed
        (with exit code descriptions).
    """
    evaluated: list[str] = []
    failed: list[str] = []

    # Create detailed evaluation log file before starting progress bar
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    log_filename = f"eval_log_{timestamp}.log"
    log_path = REPO_ROOT / log_filename

    # Log run-level metadata and job plans upfront
    with open(log_path, "w", encoding="utf-8") as log_file:
        log_file.write("Evaluation Log\n")
        log_file.write("================\n")
        log_file.write(f"Timestamp (UTC): {timestamp}\n")
        log_file.write(f"Datasets: {', '.join(datasets)}\n")
        log_file.write(f"GPU Memory UtilIZATION: {gpu_memory_utilization}\n")
        log_file.write(f"Total Jobs: {len(jobs)}\n")
        log_file.write("\n")
        log_file.write("Job Plan\n")
        log_file.write("--------\n")
        for idx, job in enumerate(jobs, start=1):
            shot = "zero-shot" if job.zero_shot else "few-shot"
            split = "test" if job.evaluate_test_split else "val"
            source = "API" if job.is_api else "open-weight"
            log_file.write(
                f"[{idx}/{len(jobs)}] {job.model_id} | "
                f"datasets: {', '.join(job.datasets)} | "
                f"languages: {', '.join(job.languages)} | "
                f"split: {split} | {shot} | {source}\n"
            )

    logger.info(f"Evaluation log: {log_path}")

    result_keys = _BenchmarkResultKeys()
    with tqdm(jobs, desc="Evaluating models", unit="model") as progress:
        for idx, job in enumerate(progress, start=1):
            progress.set_postfix_str(job.model_id)

            # Write job header to log before starting evaluation
            shot = "zero-shot" if job.zero_shot else "few-shot"
            split = "test" if job.evaluate_test_split else "val"
            source = "API" if job.is_api else "open-weight"
            job_start = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            with open(log_path, "a", encoding="utf-8") as log_file:
                log_file.write("\n")
                log_file.write(f"Job [{idx}/{len(jobs)}] Starting\n")
                log_file.write(f"Started at: {job_start}\n")
                log_file.write("-" * 40 + "\n")
                log_file.write(f"Model: {job.model_id}\n")
                log_file.write(f"Languages: {', '.join(job.languages)}\n")
                log_file.write(f"Split: {split} | {shot} | {source}\n")
                log_file.write("Output:\n")
                log_file.flush()

            # Run evaluation with log file for live output capture
            returncode, output = run_euroeval(
                model_id=job.model_id,
                languages=job.languages,
                datasets=list(job.datasets),
                evaluate_test_split=job.evaluate_test_split,
                zero_shot=job.zero_shot,
                gpu_memory_utilization=gpu_memory_utilization,
                stream_output=False,
                log_file=log_path,
            )

            # Append job completion status
            job_end = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            with open(log_path, "a", encoding="utf-8") as log_file:
                log_file.write("\n")
                log_file.write(f"Job [{idx}/{len(jobs)}] Completed\n")
                log_file.write(f"Finished at: {job_end}\n")
                log_file.write(f"Exit Code: {returncode}\n")
                log_file.write("=" * 40 + "\n")

            if returncode != 0:
                output_tail = "\n".join(output.splitlines()[-40:])
                logger.warning(
                    f"{job.model_id}: euroeval exited with code {returncode}:\n"
                    f"{output_tail}"
                )
                failed.append(f"{job.model_id} (exit {returncode})")
                continue
            missing = _job_missing_results(job=job, result_keys=result_keys.current())
            if missing:
                logger.warning(
                    f"{job.model_id}: euroeval exited 0 but produced no result for "
                    f"{', '.join(missing)}; the benchmark(s) likely errored (e.g. an "
                    "out-of-memory at model load). Counting as failed."
                )
                failed.append(f"{job.model_id} (no result)")
            else:
                evaluated.append(job.model_id)
    return evaluated, failed


class _BenchmarkResultKeys:
    """Incrementally collects ``(model, dataset, language)`` result triples.

    Tracks the ``(plain_model_id, dataset, language)`` triples present in the
    local ``euroeval_benchmark_results.jsonl`` file that ``euroeval`` CLI runs
    append to. Each :meth:`current` call parses only the bytes appended since the
    previous call (up to the last complete line), so checking every job's result
    after it runs stays ``O(results-file-size)`` across a whole run rather than
    ``O(jobs * results-file-size)``. Malformed or partially written lines are
    skipped rather than raising, so a corrupt line can never crash the run.
    """

    def __init__(self) -> None:
        """Initialise an empty tracker at the start of the results file."""
        self._offset = 0
        self._keys: set[tuple[str, str, str]] = set()

    def current(self) -> set[tuple[str, str, str]]:
        """Return the triples seen so far, parsing any newly appended lines.

        Returns:
            The set of ``(model, dataset, language)`` triples present in the
            results file, empty when the file is absent.
        """
        path = EUROEVAL_BENCHMARK_RESULTS_PATH
        if not path.exists():
            return self._keys
        data = path.read_bytes()
        # Only consume up to the last newline; a trailing partial line (e.g. one
        # still being written) is left for a later call. Cutting on ``\n`` is
        # always a safe UTF-8 boundary.
        end = data.rfind(b"\n") + 1
        if end <= self._offset:
            return self._keys
        chunk = data[self._offset : end].decode("utf-8", errors="replace")
        self._offset = end
        for record in parse_jsonl_lines(
            lines=chunk.split("\n"), source=str(path), strict=False
        ):
            model_info = t.cast(dict[str, object], record.get("model_info", {}))
            model = plain_model_id(
                str(model_info.get("name") or model_info.get("id", ""))
            )
            dataset = get_dataset(record=record)
            if not model or not dataset:
                continue
            for language in _record_languages(record=record):
                self._keys.add((model, str(dataset), language))
        return self._keys


def _record_languages(record: dict[str, object]) -> list[str]:
    """Return the language codes a result record covers.

    Args:
        record:
            A result record in EEE format.

    Returns:
        The list of language codes.
    """
    raw = (
        record.get("eval_library", {})
        .get("additional_details", {})
        .get("languages", "[]")
    )
    if isinstance(raw, list):
        return [str(code) for code in raw]
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return []
    return [str(code) for code in parsed] if isinstance(parsed, list) else []


def _job_missing_results(
    job: "Job", result_keys: set[tuple[str, str, str]]
) -> list[str]:
    """Return ``"dataset/language"`` labels a job should have produced but didn't.

    Args:
        job:
            The job that was run.
        result_keys:
            The (model, dataset, language) triples present in the local results file.

    Returns:
        The ``"dataset/language"`` labels with no result record, empty when every
        expected result is present.
    """
    model = plain_model_id(job.model_id)
    missing: list[str] = []
    for dataset in job.datasets:
        for language in job.languages:
            if (model, dataset, language) not in result_keys:
                missing.append(f"{dataset}/{language}")
    return missing


@dataclass(frozen=True)
class _ObsConfig:
    """How a model was evaluated on a (dataset, language), for mirroring."""

    validation_split: bool
    few_shot: bool
    generative: bool


def mirror_eval_config(config: _ObsConfig | None, is_api: bool) -> tuple[bool, bool]:
    """Return ``(evaluate_test_split, zero_shot)`` matching the leaderboard row.

    Mirrors how the model appears on the leaderboard for the outgoing dataset:
    the ``(val)`` variant means the validation split, otherwise the test split;
    the ``(zero-shot)`` variant means zero-shot, and only generative models are
    ever run zero-shot. When no record is available, fall back to the model-type
    default (API: validation split, zero-shot; open-weight: test, few-shot).

    Args:
        config:
            The recorded setup for the outgoing dataset, or None.
        is_api:
            Whether the model is an API model (fallback only).

    Returns:
        The ``(evaluate_test_split, zero_shot)`` flags.
    """
    if config is None:
        return (not is_api), is_api
    evaluate_test_split = not config.validation_split
    zero_shot = config.generative and not config.few_shot
    return evaluate_test_split, zero_shot


@dataclass(frozen=True)
class _Corpus:
    """Parsed results indexed for ranked-model selection and mirroring.

    Attributes:
        datasets_by_language:
            ``{language: {plain_model: {dataset, ...}}}`` for ranked-model
            selection.
        api_model_ids:
            Set of plain model ids that are API models.
        observations:
            Set of ``(plain_model_id, dataset, language)`` triples seen.
        eval_configs:
            Collapsed configs keyed by ``(plain_model_id, dataset, language)``,
            preferring test-split when both exist (for backwards compatibility
            and replacement mode).
        exact_observations:
            Set of ``(plain_model_id, dataset, language, validation_split, few_shot)``
            for exact variant-aware skip checks.
        variant_coverage:
            ``{variant_model_id: {language: {dataset, ...}}}`` tracking dataset
            coverage per displayed/variant model row (after val-row pruning).
        variant_configs:
            Configs keyed by ``(variant_model_id, dataset, language)`` for
            deriving eval config from actual leaderboard rows.
    """

    datasets_by_language: dict[str, dict[str, set[str]]]
    api_model_ids: set[str]
    observations: set[tuple[str, str, str]]
    eval_configs: dict[tuple[str, str, str], _ObsConfig]
    exact_observations: set[tuple[str, str, str, bool, bool]] = field(
        default_factory=set
    )
    variant_coverage: dict[str, dict[str, set[str]]] = field(default_factory=dict)
    variant_configs: dict[tuple[str, str, str], _ObsConfig] = field(
        default_factory=dict
    )


def build_eval_jobs(  # noqa: C901, PLR0912
    ranked: set[tuple[str, str]],
    old_dataset: str | None,
    new_datasets: tuple[str, ...],
    corpus: _Corpus,
    include_api: bool,
    selected_providers: set[str],
    force: bool,
    swapped_task: str,
    language_codes: set[str],
    generative_only: bool = False,
) -> tuple[list[Job], list[str], int]:
    """Turn ranked pairs into evaluation jobs, mirroring each model's setup.

    In swap mode (old_dataset set), mirrors the split/prompting from the old
    dataset. In add-only mode (old_dataset is None), finds the actual variant
    row(s) for the plain model whose pruned dataset coverage includes the required
    official datasets, and derives the config from those variant rows. The
    existing-result skip is exact: it matches on
    ``(plain_model_id, dataset, language, validation_split, few_shot)``, so a
    wrong split or wrong prompting does not skip.

    Args:
        ranked:
            The ranked ``(model_id, language)`` pairs.
        old_dataset:
            The outgoing dataset (whose recorded setup is mirrored), or None
            when adding.
        new_datasets:
            The datasets to evaluate on.
        corpus:
            The parsed corpus.
        include_api:
            Whether API models are evaluated.
        selected_providers:
            Provider names whose env vars are set; a known-provider API model
            from another provider is skipped.
        force:
            When True, keep pairs already holding a new-dataset result.
        swapped_task:
            The task both datasets belong to (used to compute required datasets).
        language_codes:
            The affected language codes (used to compute required datasets).
        generative_only (optional):
            Whether to skip mirrored leaderboard configs that are not generative.

    Returns:
        Tuple of jobs to run, sorted unique list of API model ids skipped, and
        count of (model, language) pairs skipped due to existing results.
    """
    # Group languages per model when the mirrored settings match, so one
    # euroeval call covers them.
    by_model: dict[tuple[str, bool, bool, bool], list[str]] = defaultdict(list)
    skipped_api_set: set[str] = set()
    skipped_existing_count: int = 0

    # Precompute the required official datasets per language (same logic as
    # ranked_model_language_pairs). In add-only mode, these are the datasets
    # whose configs we mirror.
    languages = get_all_languages()
    affected = [
        category
        for category in LEADERBOARD_CATEGORIES
        if category_includes_task(category=category, task=swapped_task)
    ]
    required_sets_by_language: dict[str, list[set[str]]] = {}
    for code in sorted(language_codes):
        language = languages.get(code)
        if language is None:
            continue
        name = language.name.lower()
        if " " in name:
            continue
        try:
            by_task = official_datasets_for_language(name)
        except ValueError:
            continue
        required_sets_by_language[code] = _required_dataset_sets(
            by_task=by_task,
            affected_categories=affected,
            old_dataset=old_dataset,
            new_datasets=new_datasets,
        )

    for model_id, code in sorted(ranked):
        is_api = model_id in corpus.api_model_ids
        if is_api:
            if not include_api:
                skipped_api_set.add(model_id)
                continue
            provider = provider_for_model_id(model_id=model_id, providers=PROVIDERS)
            if provider is not None and provider.name not in selected_providers:
                skipped_api_set.add(model_id)
                continue

        # Determine the desired config:
        # - Swap mode (old_dataset set): mirror from old dataset (existing behavior)
        # - Add-only mode (old_dataset is None): find actual variant row(s) whose
        #   pruned dataset coverage includes the required official datasets
        config_dataset = old_dataset
        variant_configs: list[_ObsConfig] = []

        if config_dataset is None:
            # In add-only mode, find variant rows that cover required datasets
            required_sets = required_sets_by_language.get(code, [])

            # Find all variant rows for this plain model in this language
            matching_variants: list[tuple[str, _ObsConfig]] = []
            model_has_variant_rows = False
            for variant_id, lang_datasets in corpus.variant_coverage.items():
                # Extract plain model from variant_id using plain_model_id()
                variant_plain = plain_model_id(variant_id)

                if variant_plain != model_id:
                    continue

                variant_datasets = lang_datasets.get(code, set())
                if not variant_datasets:
                    continue
                model_has_variant_rows = True

                # Check if this variant covers any affected category's required set
                satisfied = next(
                    (req for req in required_sets if req <= variant_datasets), None
                )
                if satisfied is None:
                    continue

                # Get config from this variant row (use any dataset it covers)
                for ds in sorted(variant_datasets & satisfied):
                    var_key = (variant_id, ds, code)
                    if var_key in corpus.variant_configs:
                        matching_variants.append(
                            (variant_id, corpus.variant_configs[var_key])
                        )
                        break

            if matching_variants:
                # Use configs from matching variant rows
                # Deduplicate by config values (same config = same job)
                seen_configs: set[tuple[bool, bool, bool]] = set()
                for _, cfg in matching_variants:
                    cfg_key = (cfg.validation_split, cfg.few_shot, cfg.generative)
                    if cfg_key not in seen_configs:
                        seen_configs.add(cfg_key)
                        variant_configs.append(cfg)
            elif model_has_variant_rows:
                # The plain model's collapsed union can cover the required datasets
                # even when no actual displayed leaderboard row does. In that case
                # there is no ranked row to mirror, so do not schedule a job.
                continue
            else:
                # Fallback for tests or legacy corpora without variant indexes.
                models_datasets = corpus.datasets_by_language.get(code, {}).get(
                    model_id, set()
                )
                required_union: set[str] = (
                    set().union(*required_sets) if required_sets else set()
                )
                for ds in sorted(required_union & models_datasets):
                    if (model_id, ds, code) in corpus.eval_configs:
                        config_dataset = ds
                        break

        # Process each distinct config (in add-only mode with multiple variants)
        configs_to_process: list[_ObsConfig | None] = []
        if variant_configs:
            # Add-only mode with variant rows: process each distinct config
            seen_configs: set[tuple[bool, bool, bool]] = set()
            for cfg in variant_configs:
                cfg_key = (cfg.validation_split, cfg.few_shot, cfg.generative)
                if cfg_key not in seen_configs:
                    seen_configs.add(cfg_key)
                    configs_to_process.append(cfg)
        else:
            # Swap mode or fallback: use single collapsed config
            config = corpus.eval_configs.get((model_id, config_dataset, code))
            configs_to_process.append(config)

        for config in configs_to_process:
            if generative_only:
                if config is None and not is_api:
                    continue
                if config is not None and not config.generative:
                    continue

            desired_eval_test_split, desired_zero_shot = mirror_eval_config(
                config=config, is_api=is_api
            )

            # Skip if an exact new-dataset observation exists with matching config.
            # When config is None (fallback), use model-type defaults for comparison.
            if not force:
                should_skip = False
                # Determine expected validation_split from desired config
                expected_validation_split = not desired_eval_test_split
                # Determine expected few_shot from desired config.
                # For non-API gen models: zero_shot = generative and not few_shot.
                # For API models: few_shot is stored directly.
                for nds in new_datasets:
                    if config is not None:
                        # Use config's actual values
                        exact_key = (
                            model_id,
                            nds,
                            code,
                            config.validation_split,
                            config.few_shot,
                        )
                    else:
                        # Fallback: use model-type defaults for comparison.
                        # API defaults: validation_split=True, few_shot=False.
                        # Non-API defaults: validation_split=False, few_shot=True.
                        fallback_few_shot = not is_api
                        exact_key = (
                            model_id,
                            nds,
                            code,
                            expected_validation_split,
                            fallback_few_shot,
                        )
                    if exact_key in corpus.exact_observations:
                        should_skip = True
                        break
                if should_skip:
                    skipped_existing_count += 1
                    continue

            by_model[
                (model_id, is_api, desired_eval_test_split, desired_zero_shot)
            ].append(code)

    jobs: list[Job] = []
    for (model_id, is_api, evaluate_test_split, zero_shot), codes in by_model.items():
        jobs.append(
            Job(
                model_id=model_id,
                datasets=new_datasets,
                languages=tuple(sorted(codes)),
                is_api=is_api,
                evaluate_test_split=evaluate_test_split,
                zero_shot=zero_shot,
            )
        )
    return jobs, sorted(skipped_api_set), skipped_existing_count


def load_corpus() -> _Corpus:
    """Load the recorded results, indexed for selection and mirroring.

    Reads the per-record JSON tree in ``RESULTS_DIR``, the optional
    ``new_results.jsonl``, and the optional ``euroeval_benchmark_results.jsonl``
    from local ``euroeval`` CLI runs. A model counts as an API model when its
    record was produced by the ``litellm`` engine or is flagged as not
    open-weight. Each ``(model, dataset, language)`` triple records its
    leaderboard variant (split + prompting), preferring the test-split record
    when both exist (that is the row the leaderboard shows).

    Builds variant-aware indexes:
    - ``exact_observations`` keyed by ``(plain_model_id, dataset, language,
      validation_split, few_shot)`` for exact skip checks.
    - ``variant_coverage`` keyed by displayed/variant model id (after val-row
      pruning) for add-only config derivation.
    - ``variant_configs`` keyed by ``(variant_model_id, dataset, language)``.

    Returns:
        The parsed corpus.

    Raises:
        click.ClickException:
            When no results can be loaded.
    """
    # Load from per-record JSON tree
    records: list[dict[str, object]] = []
    if RESULTS_DIR.exists() and any(RESULTS_DIR.rglob("*.json")):
        records.extend(load_records_from_result_tree(RESULTS_DIR))
    if NEW_RESULTS_PATH.exists():
        records.extend(load_records_from_jsonl_files([NEW_RESULTS_PATH]))
    if EUROEVAL_BENCHMARK_RESULTS_PATH.exists():
        records.extend(load_records_from_jsonl_files([EUROEVAL_BENCHMARK_RESULTS_PATH]))
    if not records:
        raise click.ClickException(
            f"No results found under {RESULTS_DIR}; cannot find ranked models."
        )

    datasets_by_language: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: defaultdict(set)
    )
    api_model_ids: set[str] = set()
    observations: set[tuple[str, str, str]] = set()
    eval_configs: dict[tuple[str, str, str], _ObsConfig] = {}
    exact_observations: set[tuple[str, str, str, bool, bool]] = set()

    # For variant-aware indexing: collect raw variant data first
    # variant_coverage_raw: {variant_model_id: {language: {dataset}}}
    variant_coverage_raw: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: defaultdict(set)
    )
    variant_configs_raw: dict[tuple[str, str, str], _ObsConfig] = {}
    split_agnostic_datasets: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: defaultdict(set)
    )

    for record in records:
        model_info = t.cast(dict[str, object], record.get("model_info", {}))
        # Fall back to model_info.id when name is missing (valid for EEE records)
        plain_model = plain_model_id(
            str(model_info.get("name") or model_info.get("id", ""))
        )
        dataset = get_dataset(record=record)
        if not plain_model or not dataset:
            continue
        if record_is_api(model_info=model_info):
            api_model_ids.add(plain_model)

        validation_split, split_agnostic = _record_validation_split(record=record)
        few_shot = get_bool_field(record, "few_shot", True)
        config = _ObsConfig(
            validation_split=validation_split,
            few_shot=few_shot,
            generative=str(
                model_info.get("additional_details", {}).get("generative")
            ).lower()
            == "true",
        )
        variant_ids = _record_variant_ids(
            model_info=model_info, validation_split=validation_split, few_shot=few_shot
        )

        for language in _record_languages(record=record):
            # Collapsed indexes (existing behavior for backwards compatibility)
            datasets_by_language[language][plain_model].add(str(dataset))
            collapsed_key = (plain_model, str(dataset), language)
            observations.add(collapsed_key)
            existing = eval_configs.get(collapsed_key)
            # Prefer the test-split record: when a model has both, the
            # leaderboard row shows the test-split variant.
            if existing is None or (
                not config.validation_split and existing.validation_split
            ):
                eval_configs[collapsed_key] = config

            # Exact observation for skip checks. Split-agnostic records apply to
            # both split variants, matching leaderboard score extraction.
            exact_observations.add(
                (plain_model, str(dataset), language, validation_split, few_shot)
            )
            if split_agnostic:
                exact_observations.add(
                    (plain_model, str(dataset), language, True, few_shot)
                )

            # Variant-aware indexes
            for variant_id in variant_ids:
                variant_coverage_raw[variant_id][language].add(str(dataset))
                variant_key = (variant_id, str(dataset), language)
                # Store config for this variant (each variant is distinct)
                if variant_key not in variant_configs_raw:
                    variant_configs_raw[variant_key] = config
                if split_agnostic:
                    split_agnostic_datasets[variant_id][language].add(str(dataset))

    _mirror_split_agnostic_variant_coverage(
        variant_coverage_raw=variant_coverage_raw,
        variant_configs_raw=variant_configs_raw,
        split_agnostic_datasets=split_agnostic_datasets,
    )
    variant_coverage = _prune_val_variant_coverage(
        variant_coverage_raw=variant_coverage_raw
    )

    logger.info(
        f"Loaded results for {len(datasets_by_language):,} language(s) "
        f"({len(api_model_ids):,} API model(s), {len(variant_coverage)} variant rows)."
    )
    return _Corpus(
        datasets_by_language=datasets_by_language,
        api_model_ids=api_model_ids,
        observations=observations,
        eval_configs=eval_configs,
        exact_observations=exact_observations,
        variant_coverage=variant_coverage,
        variant_configs=variant_configs_raw,
    )


def _mirror_split_agnostic_variant_coverage(
    variant_coverage_raw: dict[str, dict[str, set[str]]],
    variant_configs_raw: dict[tuple[str, str, str], _ObsConfig],
    split_agnostic_datasets: dict[str, dict[str, set[str]]],
) -> None:
    """Propagate test coverage to corresponding validation-split variants.

    Args:
        variant_coverage_raw: Mutable variant-to-language-to-dataset coverage.
        variant_configs_raw: Mutable per-variant evaluation settings.
        split_agnostic_datasets: Coverage for datasets that do not distinguish splits.
    """
    for variant_id in list(variant_coverage_raw):
        test_variant_id = strip_note_item(model_id=variant_id, note_item="val")
        if test_variant_id is None:
            continue
        for language, datasets in split_agnostic_datasets.get(
            test_variant_id, {}
        ).items():
            for dataset in datasets:
                test_datasets = variant_coverage_raw[test_variant_id].get(
                    language, set()
                )
                if dataset not in test_datasets:
                    continue
                variant_coverage_raw[variant_id][language].add(dataset)
                test_config = variant_configs_raw.get(
                    (test_variant_id, dataset, language)
                )
                if test_config is not None:
                    variant_configs_raw[(variant_id, dataset, language)] = _ObsConfig(
                        validation_split=True,
                        few_shot=test_config.few_shot,
                        generative=test_config.generative,
                    )


def _prune_val_variant_coverage(
    variant_coverage_raw: dict[str, dict[str, set[str]]],
) -> dict[str, dict[str, set[str]]]:
    """Keep validation variants only where they add coverage beyond test variants.

    Args:
        variant_coverage_raw: Coverage indexed by variant, language, and dataset.

    Returns:
        Coverage with redundant validation-only entries removed.
    """
    variant_coverage: dict[str, dict[str, set[str]]] = {}
    for variant_id, lang_datasets in variant_coverage_raw.items():
        non_val_equiv = strip_note_item(model_id=variant_id, note_item="val")
        if non_val_equiv is not None and non_val_equiv in variant_coverage_raw:
            non_val_coverage = variant_coverage_raw[non_val_equiv]
            pruned_lang_datasets: dict[str, set[str]] = {}
            for lang, datasets in lang_datasets.items():
                non_val_datasets = non_val_coverage.get(lang, set())
                if len(non_val_datasets) < len(datasets):
                    pruned_lang_datasets[lang] = datasets
            if pruned_lang_datasets:
                variant_coverage[variant_id] = pruned_lang_datasets
        else:
            variant_coverage[variant_id] = dict(lang_datasets)
    return variant_coverage


def _record_validation_split(record: dict[str, object]) -> tuple[bool, bool]:
    """Read and normalize the validation-split setting from a result record.

    Args:
        record: Evaluation result record whose additional details may include the flag.

    Returns:
        A pair of (validation split enabled, whether a present value was invalid).
    """
    eval_library = t.cast(dict[str, object], record.get("eval_library", {}))
    eval_additional = t.cast(
        dict[str, object], eval_library.get("additional_details", {})
    )
    if "validation_split" not in eval_additional:
        return False, False
    validation_split_norm = normalise_bool_value(
        t.cast(bool | str | None, eval_additional["validation_split"])
    )
    if validation_split_norm is None:
        return False, True
    return validation_split_norm, False


def _record_variant_ids(
    model_info: dict[str, object], validation_split: bool, few_shot: bool
) -> list[str]:
    """Build the leaderboard variant identifier, including split and shot labels.

    Args:
        model_info: Model metadata containing its name or identifier.
        validation_split: Whether the evaluation used a validation split.
        few_shot: Whether the evaluation used few-shot prompting.

    Returns:
        Variant model label including applicable note qualifiers.
    """
    variant_model = strip_anchor(
        str(model_info.get("name") or model_info.get("id", ""))
    )
    note = [] if few_shot else ["zero-shot"]
    if validation_split:
        note.append("val")
    if not note:
        return [variant_model]
    return [f"{variant_model} ({', '.join(note)})"]


def record_is_api(model_info: dict[str, object]) -> bool:
    """Return whether a record's model was evaluated via an API.

    Args:
        model_info:
            The ``model_info`` object of an EEE result record.

    Returns:
        True when produced by ``litellm`` or flagged as not open-weight.
    """
    engine = model_info.get("inference_engine", {})
    engine_name = engine.get("name", "") if isinstance(engine, dict) else ""
    if str(engine_name).lower() == "litellm":
        return True
    details = model_info.get("additional_details", {})
    open_flag = details.get("open") if isinstance(details, dict) else None
    return str(open_flag).lower() == "false"


def ranked_model_language_pairs(
    old_dataset: str | None,
    new_datasets: tuple[str, ...],
    swapped_task: str,
    language_codes: set[str],
    datasets_by_language: dict[str, dict[str, set[str]]],
) -> set[tuple[str, str]]:
    """Return ``(model_id, language)`` pairs ranked on the affected leaderboards.

    A model is ranked in a language when it holds a result for every required
    (non-orthogonal) dataset of that language's single-language leaderboard, in
    any leaderboard category the swapped task belongs to. The ``generative``
    category scores all tasks; ``all_models`` scores only NLU tasks so encoder
    models can be compared. A model ranked in *either* category is selected, so
    encoder models are included whenever the swapped task is one they can run.

    Args:
        old_dataset:
            The outgoing dataset (kept in the required set), or None when adding.
        new_datasets:
            The incoming candidates (kept out of the required set).
        swapped_task:
            The task both datasets belong to.
        language_codes:
            The affected language codes.
        datasets_by_language:
            ``{language: {model: {dataset, ...}}}`` from the corpus.

    Returns:
        The ranked ``(model_id, language)`` pairs.
    """
    languages = get_all_languages()
    affected = [
        category
        for category in LEADERBOARD_CATEGORIES
        if category_includes_task(category=category, task=swapped_task)
    ]
    if not affected:
        logger.warning(f"Task {swapped_task!r} is in no leaderboard category.")
        return set()

    ranked: set[tuple[str, str]] = set()
    for code in sorted(language_codes):
        language = languages.get(code)
        if language is None:
            logger.warning(f"Unknown language code {code!r}; skipping.")
            continue
        name = language.name.lower()
        if " " in name:
            logger.warning(f"{code!r} ({name!r}) has no standalone leaderboard.")
            continue
        try:
            by_task = official_datasets_for_language(name)
        except ValueError:
            logger.warning(f"No leaderboard datasets for {name!r}; skipping.")
            continue

        models_in_language = datasets_by_language.get(code, {})
        # Each affected category remains an independent alternative.
        required_sets = _required_dataset_sets(
            by_task=by_task,
            affected_categories=affected,
            old_dataset=old_dataset,
            new_datasets=new_datasets,
        )
        if required_sets:
            for model_id, datasets in models_in_language.items():
                if any(required <= datasets for required in required_sets):
                    ranked.add((model_id, code))
    return ranked


def resolve_api_providers(
    include_api: bool, api_providers_arg: str | None, present_providers: set[str]
) -> set[str]:
    """Resolve which API providers to run and verify their env vars.

    Args:
        include_api:
            Whether the user opted in to API evaluation.
        api_providers_arg:
            Comma-separated provider names, or None to run every provider
            present among the ranked API models.
        present_providers:
            Provider names actually present among the ranked API models.

    Returns:
        The provider names to run.

    Raises:
        click.ClickException:
            When an unknown provider is named or a selected provider's env var
            is missing.
    """
    if not include_api or not present_providers:
        return set()
    if api_providers_arg is None:
        selected = set(present_providers)
    else:
        names = {n.strip().lower() for n in api_providers_arg.split(",") if n.strip()}
        unknown = sorted(names - PROVIDERS_BY_NAME.keys())
        if unknown:
            raise click.ClickException(
                f"Unknown API provider(s): {', '.join(unknown)}. "
                f"Valid: {', '.join(PROVIDERS_BY_NAME)}."
            )
        selected = names & present_providers
    missing = [
        PROVIDERS_BY_NAME[name].env_var
        for name in sorted(selected)
        if not os.environ.get(PROVIDERS_BY_NAME[name].env_var)
    ]
    if missing:
        raise click.ClickException(
            f"Selected API provider(s) require: {', '.join(missing)} -- set the "
            "variable(s) and re-run."
        )
    if selected:
        logger.info(f"API providers enabled: {', '.join(sorted(selected))}.")
    return selected


def sync_results_from_bucket(
    old_dataset: str | None,
    new_datasets: tuple[str, ...],
    swapped_task: str,
    target_codes: set[str],
) -> None:
    """Sync relevant bucket results and consolidate into NEW_RESULTS_PATH.

    Downloads missing result files for the datasets needed to plan this swap,
    then merges the local per-record JSON tree into NEW_RESULTS_PATH (appending,
    not overwriting) so subsequent evaluations can detect and skip
    already-completed runs.

    Args:
        old_dataset:
            Dataset id being replaced, or None when adding datasets.
        new_datasets:
            Dataset ids being promoted to official.
        swapped_task:
            Task name associated with the swap.
        target_codes:
            Language codes whose leaderboard results are needed.
    """
    dataset_ids = result_sync_dataset_ids(
        old_dataset=old_dataset,
        new_datasets=new_datasets,
        swapped_task=swapped_task,
        target_codes=target_codes,
    )
    logger.info(
        "Syncing result files for %s dataset(s) from HF bucket %s...",
        len(dataset_ids),
        HF_RESULTS_BUCKET,
    )
    download_bucket_files_for_datasets(dataset_ids=dataset_ids)

    # Merge per-record JSON tree into NEW_RESULTS_PATH
    # First read existing lines to avoid duplicates
    existing_lines: set[str] = set()
    if NEW_RESULTS_PATH.exists():
        existing_lines = set(NEW_RESULTS_PATH.read_text(encoding="utf-8").split("\n"))

    # Use merge_results to consolidate tree into a temp location, then append
    # unique records to NEW_RESULTS_PATH
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".jsonl", delete=False, encoding="utf-8"
    ) as tmp:
        tmp_path = Path(tmp.name)

    try:
        record_count = merge_results(tmp_path)
        if record_count > 0:
            # Read merged records and append unique ones
            new_lines: list[str] = []
            for line in tmp_path.read_text(encoding="utf-8").split("\n"):
                if line and line not in existing_lines:
                    new_lines.append(line)

            if new_lines:
                logger.info(
                    "Consolidating %s result records into %s (%s new).",
                    record_count,
                    NEW_RESULTS_PATH,
                    len(new_lines),
                )
                with NEW_RESULTS_PATH.open("a", encoding="utf-8") as f:
                    for line in new_lines:
                        f.write(line + "\n")
            else:
                logger.info("No new result records to consolidate.")
        else:
            logger.warning("No results found in bucket.")
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def download_bucket_files_for_datasets(dataset_ids: set[str]) -> int:
    """Download missing bucket files whose filenames match dataset ids.

    Args:
        dataset_ids:
            Dataset ids used to select result files from the bucket.

    Returns:
        Number of files downloaded.

    Raises:
        RuntimeError:
            If no Hugging Face token is available.
    """
    if not dataset_ids:
        logger.warning("No dataset ids resolved for bucket sync; skipping download.")
        return 0

    hf_token = resolve_hf_token()
    if not hf_token:
        raise RuntimeError(
            "HF_TOKEN not set. Cannot sync results from Hugging Face bucket. "
            "Run 'hf auth login' or set the HF_TOKEN environment variable."
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    prefixes = tuple(f"{dataset_id}__" for dataset_id in sorted(dataset_ids))
    api = HfApi()
    to_download: list[tuple[str | BucketFile, str | Path]] = []

    logger.info(
        "Listing bucket %s for result files matching: %s",
        HF_RESULTS_BUCKET,
        ", ".join(sorted(dataset_ids)),
    )
    for entry in api.list_bucket_tree(
        bucket_id=HF_RESULTS_BUCKET, recursive=True, token=hf_token
    ):
        if not isinstance(entry, BucketFile):
            continue
        filename = Path(entry.path).name
        if not filename.endswith(".json") or not filename.startswith(prefixes):
            continue
        local_path = RESULTS_DIR / entry.path
        if not local_path.exists():
            local_path.parent.mkdir(parents=True, exist_ok=True)
            to_download.append((entry, local_path))

    if not to_download:
        logger.info("Local result cache already contains the relevant bucket files.")
        return 0

    logger.info(
        "Downloading %s relevant new file(s) from the bucket...", len(to_download)
    )
    api.download_bucket_files(
        bucket_id=HF_RESULTS_BUCKET,
        files=to_download,
        token=hf_token,
        raise_on_missing_files=False,
    )
    return len(to_download)


def result_sync_dataset_ids(
    old_dataset: str | None,
    new_datasets: tuple[str, ...],
    swapped_task: str,
    target_codes: set[str],
) -> set[str]:
    """Return dataset ids whose result files are needed for this swap.

    The swap planner needs all datasets that define whether a model is ranked on
    the affected leaderboard category, plus the incoming datasets so existing
    replacement results can be skipped.

    Args:
        old_dataset:
            Dataset id being replaced, or None when adding datasets.
        new_datasets:
            Dataset ids being promoted to official.
        swapped_task:
            Task name associated with the swap.
        target_codes:
            Language codes whose leaderboard results are needed.

    Returns:
        Dataset ids whose result files are required for the swap.
    """
    affected = [
        category
        for category in LEADERBOARD_CATEGORIES
        if category_includes_task(category=category, task=swapped_task)
    ]
    dataset_ids: set[str] = set(new_datasets)
    if old_dataset:
        dataset_ids.add(old_dataset)

    languages = get_all_languages()
    for code in sorted(target_codes):
        language = languages.get(code)
        if language is None:
            logger.warning(f"Unknown language code {code!r}; skipping result sync.")
            continue
        name = language.name.lower()
        if " " in name:
            logger.warning(f"{code!r} ({name!r}) has no standalone leaderboard.")
            continue
        try:
            by_task = official_datasets_for_language(name)
        except ValueError:
            logger.warning(f"No leaderboard datasets for {name!r}; skipping sync.")
            continue

        for category in affected:
            dataset_ids.update(
                dataset
                for task, task_datasets in by_task.items()
                if task not in ORTHOGONAL_TASKS
                and category_includes_task(category=category, task=task)
                for dataset in task_datasets
            )

    return dataset_ids


def validate_branch(branch: str) -> None:
    """Reject an empty branch name or the default branch.

    Args:
        branch:
            The requested branch name.

    Raises:
        click.ClickException:
            When the branch is empty or is the repo's default branch.
    """
    if not branch.strip():
        raise click.ClickException("--branch must be a non-empty branch name.")
    default = default_branch()
    if branch in {"main", "master", default}:
        raise click.ClickException(
            f"--branch may not be the default branch ({default!r}); pick a new "
            "branch name for the swap."
        )


# --------------------------------------------------------------------------- #
# Git + pull request
# --------------------------------------------------------------------------- #
def default_branch() -> str:
    """Return the repository's default branch name.

    Returns:
        The default branch (``origin/HEAD`` target), or ``"main"`` if it can't
        be determined.
    """
    result = _git("symbolic-ref", "refs/remotes/origin/HEAD", check=False, capture=True)
    if result.returncode == 0:
        return result.stdout.strip().rsplit("/", 1)[-1]
    return "main"


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def validate_datasets(
    old_dataset: str | None, new_datasets: tuple[str, ...]
) -> tuple[DatasetConfig | None, list[DatasetConfig]]:
    """Validate the dataset pair(s) and return their configs.

    When old_dataset is provided, it must be official and all new candidates
    must be unofficial. All datasets must belong to the same task.

    Args:
        old_dataset:
            The outgoing dataset id (expected official), or None when adding.
        new_datasets:
            The incoming candidate ids (expected unofficial).

    Returns:
        The ``(old_config, new_configs)`` pair.

    Raises:
        click.ClickException:
            When a dataset is unknown, mis-flagged, the tasks differ, or no
            new datasets are provided.
    """
    if not new_datasets:
        raise click.ClickException("At least one --new-dataset must be provided.")

    old_config = dataset_config(dataset_id=old_dataset) if old_dataset else None
    new_configs = []
    for ds_id in new_datasets:
        config = dataset_config(dataset_id=ds_id)
        if config is None:
            raise click.ClickException(f"--new-dataset {ds_id!r} has no config.")
        new_configs.append(config)

    if old_config is not None:
        if old_config.unofficial:
            raise click.ClickException(
                f"--old-dataset {old_dataset!r} must be official; it is unofficial."
            )
        # All new datasets must share the same task as the old one
        for new_config in new_configs:
            if not new_config.unofficial:
                raise click.ClickException(
                    f"--new-dataset {new_config.name!r} must be unofficial; "
                    "it is official."
                )
            if old_config.task.name != new_config.task.name:
                raise click.ClickException(
                    f"All datasets must share a task; {old_dataset!r} is "
                    f"{old_config.task.name!r} but {new_config.name!r} is "
                    f"{new_config.task.name!r}."
                )
    else:
        # When no old dataset, all new datasets must share the same task
        first_task = new_configs[0].task.name
        for new_config in new_configs[1:]:
            if not new_config.unofficial:
                raise click.ClickException(
                    f"--new-dataset {new_config.name!r} must be unofficial; "
                    "it is official."
                )
            if new_config.task.name != first_task:
                raise click.ClickException(
                    f"All new datasets must share a task; {new_configs[0].name!r} is "
                    f"{first_task!r} but {new_config.name!r} is "
                    f"{new_config.task.name!r}."
                )

    return old_config, new_configs


def validate_gh_installed() -> None:
    """Check that the GitHub CLI is installed.

    Raises:
        ClickException:
            If the Github CLI wasn't found.
    """
    try:
        subprocess.run(["gh", "version"], check=True, capture_output=True)
    except FileNotFoundError:
        raise click.ClickException(
            "GitHub CLI not found; install it from https://cli.github.com/"
        )


if __name__ == "__main__":
    main()
