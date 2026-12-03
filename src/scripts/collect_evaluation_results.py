"""Collect finished evaluation results from GitHub and regenerate leaderboards.

This script is meant to run on the maintainer's laptop. For each open
``model evaluation request`` issue that has been assigned (meaning it has
been picked up by the compute server), it:

1. Fetches the model's results JSONL from the HF bucket.
2. Concatenates all results into ``new_results.jsonl`` at the repo root.
3. Runs ``generate_leaderboards.py`` to merge the new results into the
   leaderboards.
4. Builds the static frontend, previews that artifact, and prompts for confirmation.
5. Deploys the same verified artifact to Cloudflare Pages.
6. Posts a comment and closes each processed issue.

To avoid race conditions, the script snapshots the list of results-ready
issues at the start (for logging purposes) and only closes issues with
successfully harvested results at the end (ignoring any new results-ready
issues that appeared during the run).

Required env vars
-----------------
GITHUB_TOKEN        A PAT with ``issues: write`` for the EuroEval repo.
HF_TOKEN            A Hugging Face token with write access to upload results.
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import typing as t
import urllib.error
from pathlib import Path

import click
from dotenv import load_dotenv
from huggingface_hub import BucketFile, HfApi
from huggingface_hub.errors import HfHubHTTPError
from review_volunteer_results import (
    configure_colours,
    render_model_review,
    show_and_render,
    style_status,
)
from tqdm.auto import tqdm

from euroeval_api.frontend_deployment import build_frontend, deploy_frontend
from euroeval_worker.review import (
    PublicStagingError,
    ReviewReport,
    VolunteerReviewer,
    reviewer_from_environment,
)
from leaderboards.backup import backup_results
from leaderboards.canonical_publication import BucketApi, CanonicalPublisher
from leaderboards.collection_runtime import CollectionRuntime, writer_lock
from leaderboards.collection_runtime import run as run_collection_runtime
from leaderboards.constants import (
    MODEL_REQUEST_LABEL,
    MODELS_PY_PATH,
    REPO,
    RESULTS_DIR,
    RESULTS_READY_LABEL,
)
from leaderboards.contamination_canary import (
    is_canary_record,
    process_contamination_canaries,
)
from leaderboards.github_api import close_issue, comment_on_issue, gh_request
from leaderboards.leaderboard_visibility import (
    count_ranked_entries,
    leaderboard_should_be_shown,
)
from leaderboards.progress import action_progress
from leaderboards.queue_parsing import extract_model_id
from leaderboards.records import plain_model_id
from leaderboards.result_conflict_prompt import (
    collect_model_conflicts,
    resolve_result_interactively,
)
from leaderboards.result_conflicts import (
    ConflictChoice,
    ConflictDecision,
    ConflictReason,
    resolve_result_conflict,
)
from leaderboards.result_identity import (
    ResultIdentity,
    UnresolvedResultConflictError,
    identity_from_eee_record,
    identity_to_path,
    raise_on_collision,
    sanitise_model_dir_name,
)

load_dotenv()

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger("collect_evaluation_results")

REPO_ROOT = Path(__file__).resolve().parents[2]
NEW_RESULTS_PATH = REPO_ROOT / "new_results.jsonl"

# Canonical HF bucket for storing evaluation results (public read access).
HF_RESULTS_BUCKET = "EuroEval/results"

# The leaderboard HF Space that models.py gets uploaded to.
HF_LEADERBOARD_SPACE = "EuroEval/euroeval_leaderboard"


@click.command()
@click.option(
    "--force/--no-force",
    "-f",
    default=False,
    show_default=True,
    help="Always regenerate leaderboards, even if no new results are found.",
)
@click.option("--no-colour", is_flag=True, help="Disable coloured terminal output.")
@click.option(
    "--local-review",
    is_flag=True,
    envvar="EUROEVAL_RESULTS_LOCAL_REVIEW",
    help="Collect and validate locally without deployment or issue closure.",
)
def main(
    force: bool = False, no_colour: bool = False, local_review: bool = False
) -> None:
    """Harvest finished evaluations and regenerate leaderboards.

    Local review mode requires external volunteer review confirmation and performs
    collection plus local validation/backups without deployment or issue closure.

    Args:
        force: Regenerate leaderboards even when no new results are found.
        no_colour: Disable coloured terminal output.
        local_review: Avoid all deployment, publication, and issue-closure steps.

    Raises:
        KeyboardInterrupt: If collection is interrupted.
        SystemExit: If a collection or validation step fails.
    """
    runtime = CollectionRuntime.from_environment(root=REPO_ROOT)
    report_path = os.environ.get("EUROEVAL_RESULTS_REPORT_PATH")
    _collection_phase(runtime=runtime, phase="initial-preflight")
    report: dict[str, object] = {
        "status": "running",
        "has_new_results": False,
        "newly_added_models": [],
        "updated_models": [],
    }
    _collection_report(runtime=runtime, report_path=report_path, report=report)
    stack = contextlib.ExitStack()
    try:
        if runtime is not None:
            stack.enter_context(writer_lock(root=REPO_ROOT))
        before = _result_inventory() if (report_path or runtime is not None) else {}
        configure_colours(no_colour=no_colour)
        check_required_env_vars()
        accepted_results: dict[ResultIdentity, str] = {}
        accepted_predecessors: dict[ResultIdentity, str | None] = {}
        if local_review:
            try:
                confirmed = input("External volunteer review complete? [y/N]: ")
            except (EOFError, KeyboardInterrupt):
                confirmed = ""
            if confirmed.strip().casefold() not in {"y", "yes"}:
                logger.error("External volunteer review was not confirmed; stopping.")
                report["status"] = "blocked"
                sys.exit(1)
        else:
            try:
                should_continue = preflight_volunteer_review(
                    accepted_results=accepted_results,
                    accepted_predecessors=accepted_predecessors,
                )
            except PublicStagingError:
                sys.exit(1)
            if not should_continue:
                report["status"] = "blocked"
                return

        _collection_phase(runtime=runtime, phase="collecting")
        with action_progress(description="Fetching evaluation requests"):
            issues = _fetch_issues()
        harvested = _harvest_results(issues)
        manual_lines = _load_manual_results()
        if runtime is not None:
            _check_manual_results_scope(manual_lines=manual_lines)
            manual_models = [
                plain_model_id(identity_from_eee_record(record=json.loads(line))[0])
                for line in manual_lines
            ]
            runtime.record_manual_models(models=manual_models)
        all_lines = [line for _, lines in harvested for line in lines] + manual_lines

        if not all_lines:
            logger.info("Nothing to merge.")
            if not force:
                report["status"] = "completed"
                return
            logger.info("Forcing leaderboard regeneration despite no new results.")
        elif not upload_results_to_hf(
            new_results_path=NEW_RESULTS_PATH,
            pending_lines=all_lines,
            accepted_results=accepted_results,
            accepted_predecessors=accepted_predecessors,
        ):
            sys.exit(1)

        _collection_phase(runtime=runtime, phase="generating")
        if not regenerate_leaderboards(force=force):
            logger.error(
                "Aborting: not closing issues because leaderboard regeneration failed."
            )
            sys.exit(1)
        _collection_phase(runtime=runtime, phase="validating")
        if not verify_leaderboards():
            logger.error(
                "Aborting: leaderboard validation failed. "
                "Check the logs above, fix the issue, and redeploy manually."
            )
            sys.exit(1)

        local_only = local_review or (
            runtime is not None and not runtime.enter_production()
        )
        if local_only:
            backup_path = backup_results()
            if backup_path:
                logger.info("Created backup at %s.", backup_path)
            after = _result_inventory() if (report_path or runtime is not None) else {}
            added, updated = _summarise_inventory(before=before, after=after)
            report.update(
                status="completed",
                has_new_results=bool(added or updated),
                newly_added_models=added,
                updated_models=updated,
            )
            return

        _run_production_tail(harvested=harvested)
        if report_path or runtime is not None:
            after = _result_inventory()
            added, updated = _summarise_inventory(before=before, after=after)
            report.update(
                status="completed",
                has_new_results=bool(added or updated),
                newly_added_models=added,
                updated_models=updated,
            )
    except (Exception, SystemExit, KeyboardInterrupt):
        if report["status"] != "blocked":
            report["status"] = "failed"
        raise
    finally:
        try:
            _collection_report(runtime=runtime, report_path=report_path, report=report)
        finally:
            stack.close()


def _check_manual_results_scope(manual_lines: list[str]) -> None:
    """Reject unsafe manual ingestion before any canonical publication.

    Args:
        manual_lines: Exact manual result records about to be consumed.

    Raises:
        RuntimeError: If exclusions are unavailable or a manual model is unresolved.
    """
    if not manual_lines:
        return
    if not os.environ.get("HF_STAGING_BUCKET"):
        raise RuntimeError(
            "Manual ingestion requires a verified volunteer review scope"
        )
    reviewer = reviewer_from_environment()
    excluded = set(reviewer.list_rejected_models())
    for submission_id, _, _, _ in reviewer.list_pending_submissions():
        report = reviewer.show(submission_id=submission_id)
        if not report.model_id:
            raise RuntimeError("Pending submission has no trusted model identity")
        excluded.add(report.model_id)
    excluded_bases = {
        plain_model_id(model).split("@")[0].split("#")[0].casefold()
        for model in excluded
    }
    for line in manual_lines:
        model = plain_model_id(identity_from_eee_record(record=json.loads(line))[0])
        if model.split("@")[0].split("#")[0].casefold() in excluded_bases:
            raise RuntimeError(f"Manual model {model} is rejected or pending review")


def _collection_phase(runtime: CollectionRuntime | None, phase: str) -> None:
    """Publish the current collector phase when this process is supervised.

    Args:
        runtime: Bound runtime, or None for in-process interactive callers.
        phase: The phase about to start.
    """
    if runtime is not None:
        runtime.phase(value=phase)


def _collection_report(
    runtime: CollectionRuntime | None,
    report_path: str | None,
    report: dict[str, object],
) -> None:
    """Publish the same collection outcome to the runtime and explicit caller.

    Args:
        runtime: Bound runtime, if this process was supervised.
        report_path: Optional caller-provided report path.
        report: The current collection outcome.
    """
    if runtime is not None:
        runtime.update_report(report=report)
    if report_path:
        _write_collection_report(path=Path(report_path), report=report)


def _write_collection_report(*, path: Path, report: dict[str, object]) -> None:
    """Atomically replace the machine-readable collection report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(report, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _fetch_issues() -> list[dict]:
    """Fetch open model evaluation request issues.

    Returns:
        List of issue dictionaries.
    """
    logger.info("Fetching open model evaluation request issues...")
    try:
        issues = list_open_request_issues()
    except urllib.error.HTTPError as e:
        logger.error(f"Failed to list issues: {e}")
        sys.exit(1)
    logger.info(f"Found {len(issues)} open issue(s); scanning for results.")
    return issues


def list_open_request_issues() -> list[dict]:
    """Return open model-evaluation-request issues that have results ready.

    Returns:
        The list of open issues carrying both the queue label and the
        ``results-ready`` label, with pull requests filtered out.
    """
    issues = gh_request(
        path=f"/repos/{REPO}/issues",
        params={
            "state": "open",
            "labels": f"{MODEL_REQUEST_LABEL},{RESULTS_READY_LABEL}",
            "per_page": "100",
        },
    )
    assert isinstance(issues, list)
    return [i for i in issues if "pull_request" not in i]


def _harvest_results(issues: list[dict]) -> list[tuple[int, list[str]]]:
    """Harvest results from issues.

    Args:
        issues:
            Issue dictionaries to check for available bucket results.

    Returns:
        List of tuples with (issue_number, result_lines).
    """
    snapshot_issue_numbers = {issue["number"] for issue in issues}
    logger.info(f"Snapshot: {len(snapshot_issue_numbers)} issue(s) to process.")

    harvested: list[tuple[int, list[str]]] = []
    with tempfile.TemporaryDirectory(prefix="euroeval-harvest-") as scratch:
        scratch_dir = Path(scratch)
        for issue in tqdm(issues, desc="Harvesting evaluation requests", unit="issue"):
            number = issue["number"]
            lines = find_results_for_issue(issue=issue, destination=scratch_dir)
            if not lines:
                logger.info(f"#{number}: no results in bucket yet -- skipping.")
                continue
            logger.info(f"#{number}: found {len(lines)} result line(s).")
            harvested.append((number, lines))
    return harvested


def find_results_for_issue(
    issue: dict, *, destination: Path | None = None
) -> list[str] | None:
    """Fetch the model's JSON results from the HF bucket tree.

    Downloads all JSON files for the model's directory from the bucket
    and returns them as JSON strings.

    Args:
        issue:
            The issue object containing the model evaluation request.
        destination (optional):
            Isolated directory for downloaded files. Defaults to RESULTS_DIR.

    Returns:
        List of JSON strings for all results for this model,
        or None if no results exist yet.
    """
    number = issue["number"]
    title = issue.get("title") or ""
    body = issue.get("body")

    model_id = extract_model_id(title=title, body=body)
    if not model_id:
        logger.warning(f"#{number}: could not extract model_id from issue.")
        return None

    model_dir = sanitise_model_dir_name(model_id)
    download_dir = destination or RESULTS_DIR

    try:
        api = HfApi()
        # Stream the recursive tree: its size is unknown, and buffering every
        # bucket entry before filtering needlessly duplicates the listing in memory.
        model_files = [
            bucket_file
            for bucket_file in tqdm(
                api.list_bucket_tree(
                    bucket_id=HF_RESULTS_BUCKET, prefix=f"{model_dir}/", recursive=True
                ),
                desc=f"#{number}: searching bucket",
                unit="file",
            )
            if isinstance(bucket_file, BucketFile)
            and bucket_file.path.startswith(model_dir + "/")
            and bucket_file.path.endswith(".json")
        ]

        if not model_files:
            logger.info(f"#{number}: no results found for model {model_id}.")
            return None

        # Download all files for this model
        files_spec: list[tuple[str | BucketFile, str | Path]] = [
            (f, download_dir / f.path) for f in model_files
        ]
        api.download_bucket_files(
            bucket_id=HF_RESULTS_BUCKET, files=files_spec, raise_on_missing_files=False
        )
    except Exception as e:
        logger.warning(f"#{number}: failed to download results from bucket: {e}")
        return None

    # Collect all JSON records
    results: list[str] = []
    for bucket_file in model_files:
        local_path = download_dir / bucket_file.path
        if not local_path.exists():
            logger.warning(f"Downloaded file not found: {local_path}")
            continue
        try:
            content = local_path.read_text(encoding="utf-8")
            record = json.loads(content)  # validates and parses
            results.append(
                json.dumps(record, separators=(",", ":"))
            )  # compact to single line
        except (json.JSONDecodeError, OSError) as e:
            logger.warning(f"Failed to read {local_path}: {e}")

    if results:
        logger.info(f"#{number}: fetched {len(results)} result(s) from bucket.")
    return results


def _load_manual_results() -> list[str]:
    """Load manually added results from new_results.jsonl.

    Returns:
        List of result lines from the manual results file.
    """
    if not NEW_RESULTS_PATH.exists():
        return []
    manual_lines = [
        line
        for line in NEW_RESULTS_PATH.read_text(encoding="utf-8").split("\n")
        if line.strip()
    ]
    if manual_lines:
        logger.info(f"Found {len(manual_lines)} manually added result line(s).")
    return manual_lines


def _result_inventory() -> dict[ResultIdentity, dict[str, object]]:
    """Read valid canonical result records without hashing the corpus.

    Returns:
        Valid result records indexed by their semantic identity.
    """
    records: dict[ResultIdentity, dict[str, object]] = {}
    for path in RESULTS_DIR.glob("*/*.json"):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            identity = identity_from_eee_record(record)
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue
        if not is_canary_record(record):
            records[identity] = record
    return records


def _run_production_tail(*, harvested: list[tuple[int, list[str]]]) -> None:
    """Run deployment and issue-closure steps excluded from local review."""
    with action_progress(description="Building and verifying frontend"):
        build_failed = build_frontend(project_dir=REPO_ROOT)
    if build_failed:
        logger.error("Aborting: static frontend build or verification failed.")
        sys.exit(1)
    if not preview_in_dev_server():
        logger.info("Deployment aborted by user.")
        sys.exit(0)
    with action_progress(description="Updating model inventory"):
        _commit_and_push_openai_models()
    with action_progress(description="Deploying verified frontend"):
        deployed = deploy_to_pages()
    if not deployed:
        logger.error("Aborting: not closing issues because the Pages deploy failed.")
        sys.exit(1)
    with action_progress(description="Syncing leaderboard Space"):
        _sync_hf_space()
    # The generator already snapshots and archives the final result tree.
    _close_harvested_issues(harvested=harvested)


def _close_harvested_issues(harvested: list[tuple[int, list[str]]]) -> None:
    """Close issues with successfully harvested results.

    Args:
        harvested:
            Issue numbers and their successfully harvested result lines.
    """
    for number, _ in tqdm(harvested, desc="Closing evaluation requests", unit="issue"):
        try:
            comment_on_issue(
                number=number, body="Results now live on the leaderboards!"
            )
            close_issue(number=number)
            logger.info(f"#{number}: closed.")
        except urllib.error.HTTPError as e:
            logger.error(f"#{number}: failed to close: {e}")


def _commit_and_push_openai_models() -> None:
    """Commit and push openai_models.yaml and dataset_split_sizes.json to git."""
    for fname in ["openai_models.yaml", "dataset_split_sizes.json"]:
        subprocess.run(["git", "add", f"src/leaderboards/{fname}"])
        if subprocess.run(["git", "status"]).returncode == 0:
            subprocess.run(["git", "commit", "-m", f"chore: Update {fname}."])
            subprocess.run(["git", "push"])
            logger.info(f"Pushed {fname!r} to git.")


def _sync_hf_space() -> None:
    """Sync model list to HF Space."""
    models_file = MODELS_PY_PATH
    if models_file.exists():
        _upload_model_list_to_space(models_file)
    else:
        logger.warning(f"{models_file} does not exist; skipping HF Space upload.")


def _upload_model_list_to_space(models_file: Path) -> None:
    """Upload the generated models.py to the leaderboard HF Space.

    Args:
        models_file:
            Path to the generated models.py file.
    """
    api = HfApi()
    try:
        api.upload_file(
            path_or_fileobj=models_file,
            path_in_repo="models.py",
            repo_id=HF_LEADERBOARD_SPACE,
            repo_type="space",
        )
        logger.info(f"Uploaded {models_file.name} to {HF_LEADERBOARD_SPACE}.")
    except Exception as e:  # noqa: BLE001
        logger.error(
            f"Failed to upload models.py to {HF_LEADERBOARD_SPACE}: {e}", exc_info=True
        )


def deploy_to_pages() -> bool:
    """Deploy the already-built static artifact to Cloudflare Pages.

    Returns:
        True if Wrangler deploys the verified artifact successfully.
    """
    status = deploy_frontend(project_dir=REPO_ROOT)
    if status:
        logger.error("Cloudflare Pages deployment failed (exit %s).", status)
        return False
    return True


def preview_in_dev_server() -> bool:
    """Preview the built static artifact and ask before production deployment.

    Returns:
        True if the user confirms deployment, False otherwise.
    """
    logger.info("Starting local static preview...")
    try:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 4173))
    except OSError:
        logger.error("Preview port 4173 is already occupied.")
        return False

    try:
        preview_process = subprocess.Popen(
            [
                "pnpm",
                "exec",
                "vite",
                "preview",
                "--host",
                "localhost",
                "--port",
                "4173",
                "--strictPort",
            ],
            cwd=REPO_ROOT,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
    except FileNotFoundError:
        logger.error("pnpm was not found on PATH.")
        return False

    try:
        ready = False
        start_time = time.time()
        while time.time() - start_time < 60:
            if preview_process.poll() is not None:
                output = preview_process.stdout.read() if preview_process.stdout else ""
                logger.error("Preview server exited unexpectedly: %s", output)
                return False
            try:
                with socket.create_connection(("localhost", 4173), timeout=1):
                    if preview_process.poll() is None:
                        ready = True
                    break
            except OSError:
                time.sleep(1)

        if not ready:
            logger.error("Preview server failed to start within 60 seconds.")
            return False

        logger.info("Preview running at http://localhost:4173")
        print("\nPlease review the generated leaderboards at http://localhost:4173.\n")
        while True:
            response = input("Does everything look alright? [Y/n]: ").strip().lower()
            if response in ("", "y", "yes"):
                return True
            if response in ("n", "no"):
                return False
            print("Please answer 'y' or 'n'.")
    except (EOFError, KeyboardInterrupt):
        logger.info("Preview review interrupted.")
        return False
    finally:
        _stop_preview_process(preview_process)


def _stop_preview_process(preview_process: subprocess.Popen[str]) -> None:
    """Stop the preview process group, escalating if graceful shutdown stalls.

    Args:
        preview_process: The process started for the local preview.
    """
    if preview_process.poll() is not None:
        return
    try:
        os.killpg(preview_process.pid, signal.SIGTERM)
        preview_process.wait(timeout=10)
    except ProcessLookupError:
        return
    except subprocess.TimeoutExpired:
        try:
            os.killpg(preview_process.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        preview_process.wait()


def _summarise_inventory(
    *,
    before: dict[ResultIdentity, dict[str, object]],
    after: dict[ResultIdentity, dict[str, object]],
) -> tuple[list[str], list[str]]:
    """Summarise model-level result additions and meaningful payload updates.

    Returns:
        Sorted newly added and updated model IDs.
    """
    before_models = {identity[0] for identity in before}
    new_models: set[str] = set()
    updated_models: set[str] = set()
    for identity, current in after.items():
        previous = before.get(identity)
        if previous is None:
            if identity[0] not in before_models:
                new_models.add(identity[0])
            else:
                updated_models.add(identity[0])
            continue
        decision = resolve_result_conflict(current=previous, candidate=current)
        has_payload_change = any(
            difference.category == "payload" for difference in decision.differences
        )
        if has_payload_change or decision.reason is ConflictReason.ENGINE_PREFERENCE:
            updated_models.add(identity[0])
    return sorted(new_models), sorted(updated_models - new_models)


def check_required_env_vars() -> None:
    """Verify that the required tokens are set, exiting cleanly otherwise.

    ``HUGGINGFACE_API_KEY`` is accepted as an alias for ``HF_TOKEN`` (it is
    copied over when the ``leaderboards`` package is imported), so only
    ``HF_TOKEN`` is checked here. A missing ``HF_TOKEN`` would otherwise
    degrade silently into empty bucket reads and a failed upload.
    """
    missing = [var for var in ("GITHUB_TOKEN", "HF_TOKEN") if not os.environ.get(var)]
    if missing:
        logger.error(
            f"Missing required env var(s): {', '.join(missing)}. "
            "Set them (e.g. in a .env file) and re-run."
        )
        sys.exit(1)


def preflight_volunteer_review(
    accepted_results: dict[ResultIdentity, str] | None = None,
    accepted_predecessors: dict[ResultIdentity, str | None] | None = None,
) -> bool:
    """Review staged results and append accepted records to the collection input.

    Args:
        accepted_predecessors (optional): Canonical digests observed before approval,
            with None recording reviewed absence.
        accepted_results (optional): In-memory explicit incoming choices for upload.

    Returns:
        Whether leaderboard collection should continue. ``False`` means the
        operator cancelled the opt-in prompt or the requested review could not
        be completed safely.

    Raises:
        PublicStagingError:
            If Hugging Face confirms that the staging bucket is public.
    """
    if not os.environ.get("HF_STAGING_BUCKET") or not os.environ.get("HF_TOKEN"):
        logger.warning(
            "Volunteer review preflight skipped: private staging is not configured."
        )
        return True

    if not _stdin_is_interactive():
        logger.warning("Standard input is not interactive; skipping volunteer review.")
        return True
    try:
        answer = input(
            "Review volunteer submissions before continuing with leaderboard "
            "generation? [y/N]: "
        )
    except (EOFError, KeyboardInterrupt):
        logger.warning("Review cancelled before collection; no decisions were made.")
        return False
    if answer.strip().lower() not in {"y", "yes"}:
        logger.info("Continuing without reviewing volunteer submissions.")
        return True

    _collection_phase(
        runtime=CollectionRuntime.from_environment(root=REPO_ROOT),
        phase="volunteer-review",
    )
    try:
        logger.info("Checking volunteer review submissions; this may take a while.")
        reviewer = reviewer_from_environment()
        pending = reviewer.list_pending_submissions()
    except PublicStagingError:
        logger.error("Refusing to continue: configured volunteer staging is public.")
        raise
    except Exception:
        logger.warning(
            "Volunteer review preflight unavailable; continuing with canonical results."
        )
        return True

    if not pending:
        return True

    submission_ids = [summary[0] for summary in pending]
    review_error = False
    try:
        groups = reviewer.group_submissions_by_model(submission_ids=submission_ids)
    except (EOFError, KeyboardInterrupt):
        logger.warning("Review cancelled; nothing collected.")
        return False
    except Exception:
        logger.exception("Could not group pending submissions; collection stopped.")
        return False
    for group in groups:
        try:
            reports: list[ReviewReport] = []
            with tqdm(
                total=len(group), desc="Loading model", unit="language", mininterval=0
            ) as progress:
                for submission_id in group:
                    reports.append(reviewer.show(submission_id=submission_id))
                    progress.update(1)
            if len({r.model_id for r in reports}) != 1:
                logger.error("Model changed; inspect the submissions again.")
                review_error = True
                continue
            if not _validate_review_canaries(reports=reports):
                review_error = True
                continue
            render_model_review(reports=reports)
            _review_model(
                reviewer=reviewer,
                reports=reports,
                accepted_results=accepted_results,
                accepted_predecessors=accepted_predecessors,
            )
        except (EOFError, KeyboardInterrupt):
            logger.warning("Review cancelled; collection stopped before side effects.")
            return False
        except Exception:
            logger.exception("Could not review model; collection stopped.")
            review_error = True
    if review_error:
        logger.error(
            "Volunteer review had errors; collection stopped. "
            "Accepted results remain in new_results.jsonl."
        )
        return False
    return True


def _review_model(
    reviewer: VolunteerReviewer,
    reports: list[ReviewReport],
    accepted_results: dict[ResultIdentity, str] | None,
    accepted_predecessors: dict[ResultIdentity, str | None] | None = None,
) -> None:
    """Record one local choice for all submitted languages of a model.

    Args:
        reviewer: Evidence loader used only when details are requested.
        reports: Already validated model submissions.
        accepted_results: Incoming choices carried to the normal upload phase.
        accepted_predecessors: Optional review-time canonical digest evidence.

    Raises:
        KeyboardInterrupt: If the user stops review before collection.
    """
    while True:
        lines = {
            record.identity: json.dumps(
                json.loads(record.content), separators=(",", ":")
            )
            for report in reports
            for record in report.records
            if not (
                record.identity[1] == "contamination-canary"
                or record.identity[1].startswith("contamination-canary-")
            )
        }
        predecessors: dict[ResultIdentity, str | None] = {}
        for identity in lines:
            path = RESULTS_DIR / identity_to_path(identity)
            predecessors[identity] = (
                hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
            )
        action = (
            input(
                "All languages: "
                + style_status("[a] Accept submitted / replace existing", success=True)
                + "  "
                + style_status("[r] Keep existing", success=False)
                + "  [d] Details  [s] Skip  [q] Stop: "
            )
            .strip()
            .lower()
        )
        if action in {"q", "quit"}:
            raise KeyboardInterrupt
        if action in {"", "s", "skip", "n", "no", "r", "reject"}:
            return
        if action in {"d", "details"}:
            reports = [
                show_and_render(
                    submission_id=r.submission_id, reviewer=reviewer, verbose=True
                )
                for r in reports
            ]
            continue
        if action not in {"a", "approve", "y", "yes"}:
            logger.info("Choose accept, keep existing, details, skip, or stop.")
            continue
        if lines:
            content = ("\n".join(lines.values()) + "\n").encode("utf-8")
            with NEW_RESULTS_PATH.open("ab+") as output:
                if output.tell():
                    output.seek(-1, os.SEEK_END)
                    if output.read(1) != b"\n":
                        content = b"\n" + content
                output.write(content)
            if accepted_results is not None:
                accepted_results.update(lines)
            if accepted_predecessors is not None:
                accepted_predecessors.update(predecessors)
        logger.info(
            "Accepted %s dataset results for %s; ready for upload.",
            len(lines),
            reports[0].model_id,
            extra={"review_success": True},
        )
        return


def _stdin_is_interactive() -> bool:
    """Return whether stdin can safely be used for the review prompt.

    Returns:
        Whether stdin reports itself as an interactive terminal.
    """
    try:
        return sys.stdin.isatty()
    except (AttributeError, OSError):
        return False


def _validate_review_canaries(reports: list[ReviewReport]) -> bool:
    """Require private canary evidence to score cleanly before local acceptance.

    Args:
        reports: Validated submissions for one model.

    Returns:
        Whether canary evidence is scoreable and does not flag the model.
    """
    canary_records = [
        json.loads(record.content)
        for report in reports
        for record in report.records
        if is_canary_record(record=json.loads(record.content))
    ]
    collected = False
    for record in canary_records:
        details = record.get("eval_library", {}).get("additional_details", {})
        evidence = details.get("contamination_canary_evidence")
        if isinstance(evidence, str):
            evidence = json.loads(evidence)
        if isinstance(evidence, dict) and evidence.get("status") == "collected":
            collected = True
    if not collected:
        return True
    try:
        _, _, excluded_models, report = process_contamination_canaries(
            records=canary_records
        )
    except Exception:
        logger.exception(
            "Private contamination-canary scoring failed; acceptance stopped."
        )
        return False
    outcomes = report.get("models")
    if (
        report.get("status") != "scored"
        or not isinstance(outcomes, list)
        or any(
            not isinstance(item, dict) or item.get("status") != "scored"
            for item in outcomes
        )
        or reports[0].model_id in excluded_models
    ):
        logger.error(
            "Private contamination-canary evidence is invalid or flagged; "
            "acceptance stopped."
        )
        return False
    return True


def regenerate_leaderboards(force: bool = False) -> bool:
    """Run the existing leaderboard-generation script.

    Args:
        force (optional):
            Whether to force leaderboard generation even if no updates are found.
            Defaults to False.

    Returns:
        True if the subprocess exited cleanly, otherwise False.
    """
    script_path = Path(__file__).resolve().parent / "generate_leaderboards.py"
    cmd = [sys.executable, str(script_path), "--upload"]
    if force:
        cmd.append("--force")
    logger.info(f"Running: {' '.join(cmd)}")
    try:
        subprocess.run(cmd, check=True, cwd=REPO_ROOT)
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"generate_leaderboards failed (exit {e.returncode}).")
        return False


def upload_results_to_hf(
    new_results_path: Path,
    *,
    pending_lines: list[str] | None = None,
    accepted_results: dict[ResultIdentity, str] | None = None,
    accepted_predecessors: dict[ResultIdentity, str | None] | None = None,
) -> bool:
    """Upload results to Hugging Face bucket.

    Loads existing results from local RESULTS_DIR, resolves incoming conflicts
    under the shared automatic policy and owner-choice adapter, then syncs
    changed files back to the bucket.

    Args:
        new_results_path:
            Path to the newly harvested results file (JSONL format).
        pending_lines (optional): Fully harvested and manually staged lines to resolve
            without rewriting the staging file first.
        accepted_predecessors (optional): Canonical digests observed before approval,
            with None recording reviewed absence.
        accepted_results (optional): Exact incoming records already accepted in review.

    Returns:
        True if upload succeeded, False otherwise.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Capture exact predecessors during the existing load, not a second tree scan.
    source_bytes: dict[ResultIdentity, bytes] = {}
    decisions: list[ConflictDecision] = []
    try:
        model_choices: dict[str, ConflictChoice] = {}
        local_records: list[tuple[Path, bytes, dict]] = []
        conflict_inventory = _collect_model_conflicts(
            lines=pending_lines,
            source_path=new_results_path,
            local_records=local_records,
        )
        existing = _load_existing_results(
            sources=source_bytes,
            decisions=decisions,
            model_choices=model_choices,
            model_conflicts=conflict_inventory,
            local_records=local_records,
        )

        _assert_review_predecessors(
            accepted_results=accepted_results or {},
            accepted_predecessors=accepted_predecessors,
            sources=source_bytes,
        )

        # Resolve the batch before touching staging, results, or checkpoints.
        _process_new_results(
            new_results_path,
            existing,
            decisions=decisions,
            lines=pending_lines,
            accepted_results=accepted_results,
            model_choices=model_choices,
            model_conflicts=conflict_inventory,
        )
    except (UnresolvedResultConflictError, ValueError) as error:
        logger.error("Result collection aborted: %s", error)
        return False

    # Bind publication evidence only to the canonical predecessor and final winner.
    explicit_identities = {decision.evidence.identity for decision in decisions}
    for identity in explicit_identities:
        original_bytes = source_bytes.get(identity)
        if original_bytes is None:
            decisions[:] = [
                item for item in decisions if item.evidence.identity != identity
            ]
            continue
        original_record = json.loads(original_bytes)
        final_record = existing[identity]
        final_bytes = json.dumps(final_record, separators=(",", ":")).encode("utf-8")
        prior = next(
            item for item in reversed(decisions) if item.evidence.identity == identity
        )
        current_digest = hashlib.sha256(original_bytes).hexdigest()
        final_digest = hashlib.sha256(final_bytes).hexdigest()
        exact_pair = (
            prior.evidence.current_sha256 == current_digest
            and prior.evidence.candidate_sha256 == final_digest
        )
        if final_record == original_record:
            decisions[:] = [
                item for item in decisions if item.evidence.identity != identity
            ]
            continue
        prior_choice = next(
            (
                item
                for item in reversed(decisions)
                if item.evidence.identity == identity
            ),
            None,
        )
        # A previous explicit choice selected this exact final contender. Bind it
        # as incoming against the canonical predecessor; positional choices cannot
        # be reused after the comparison roles have changed.
        if prior_choice is not None and final_record != original_record:
            prior = resolve_result_conflict(
                current=original_record,
                candidate=final_record,
                current_bytes=original_bytes,
                candidate_bytes=final_bytes,
                choice=ConflictChoice.INCOMING,
            )
        elif not exact_pair:
            automatic = resolve_result_conflict(
                current=original_record,
                candidate=final_record,
                current_bytes=original_bytes,
                candidate_bytes=final_bytes,
            )
            if accepted_results and accepted_results.get(
                identity
            ) == final_bytes.decode("utf-8"):
                prior = resolve_result_conflict(
                    current=original_record,
                    candidate=final_record,
                    current_bytes=original_bytes,
                    candidate_bytes=final_bytes,
                    choice=ConflictChoice.INCOMING,
                )
            elif automatic.needs_choice:
                try:
                    prior = resolve_result_interactively(
                        current=original_record,
                        candidate=final_record,
                        current_bytes=original_bytes,
                        candidate_bytes=final_bytes,
                        model_choices=model_choices,
                        model_conflicts=conflict_inventory.get(identity[0]),
                    )
                except UnresolvedResultConflictError as error:
                    logger.error("Result collection aborted: %s", error)
                    return False
            else:
                if automatic.selected is ConflictChoice.STORED:
                    existing[identity] = original_record
                decisions[:] = [
                    item for item in decisions if item.evidence.identity != identity
                ]
                continue
        decisions[:] = [
            item for item in decisions if item.evidence.identity != identity
        ]
        if prior.selected is ConflictChoice.STORED:
            existing[identity] = original_record
        elif prior.selected is ConflictChoice.INCOMING:
            decisions.append(
                resolve_result_conflict(
                    current=original_record,
                    candidate=final_record,
                    current_bytes=original_bytes,
                    candidate_bytes=final_bytes,
                    choice=ConflictChoice.INCOMING,
                )
            )

    # Check if we got any results
    if not existing:
        logger.warning("No valid results to upload.")
        return False

    # === VALIDATE PHASE: build path->identity map before any mutation ===
    _validate_paths(existing)
    checkpoint_records, checkpoint_sources = _checkpoint_publication_inputs(
        pending_lines=pending_lines,
        existing=existing,
        source_bytes=source_bytes,
        decisions=decisions,
    )
    try:
        publisher = CanonicalPublisher(
            api=t.cast(BucketApi, HfApi()),
            token=os.environ.get("HF_TOKEN", ""),
            bucket=HF_RESULTS_BUCKET,
        )
        prepare_options = {"decisions": decisions} if decisions else {}
        publisher.prepare(
            records=checkpoint_records, sources=checkpoint_sources, **prepare_options
        )
    except (HfHubHTTPError, RuntimeError, ValueError) as error:
        logger.error("Could not checkpoint publication evidence: %s", error)
        return False
    publication_identities: set[ResultIdentity] | None = None
    if pending_lines is not None:
        publication_identities = _staged_result_identities(
            lines=pending_lines, decisions=decisions
        )
        staged = [
            json.dumps(existing[identity], separators=(",", ":"))
            for identity in sorted(publication_identities, key=identity_to_path)
            if identity in existing and not is_canary_record(existing[identity])
        ]
        new_results_path.write_text(
            "\n".join(staged) + ("\n" if staged else ""), encoding="utf-8"
        )
    # === MUTATE PHASE: only after validation and evidence checkpoint ===
    records_to_write = existing
    if publication_identities is not None:
        records_to_write = {
            identity: record
            for identity, record in existing.items()
            if identity in publication_identities
        }
    records_written, records_unchanged = _write_changed_records(
        existing=records_to_write
    )

    # Remove stale ROOT-level RESULTS_DIR/*.jsonl artefacts
    _cleanup_stale_artefacts()

    if not records_written:
        logger.info(
            f"All {records_unchanged:,} local records unchanged; verifying publication."
        )

    logger.info(
        f"Wrote {records_written:,} changed record file(s) "
        f"({records_unchanged:,} unchanged) to {RESULTS_DIR}, uploading to bucket..."
    )

    publication_records = existing
    publication_sources = source_bytes
    publication_decisions = decisions
    if publication_identities is not None:
        publication_records = {
            identity: record
            for identity, record in existing.items()
            if identity in publication_identities
        }
        publication_sources = {
            identity: content
            for identity, content in source_bytes.items()
            if identity in publication_identities
        }
        publication_decisions = [
            decision
            for decision in decisions
            if decision.evidence.identity in publication_identities
        ]

    return _upload_to_bucket(
        records=publication_records,
        source_bytes=publication_sources,
        decisions=publication_decisions,
        accepted_results=accepted_results,
        accepted_predecessors=accepted_predecessors,
    )


def _assert_review_predecessors(
    accepted_results: dict[ResultIdentity, str],
    accepted_predecessors: dict[ResultIdentity, str | None] | None,
    sources: dict[ResultIdentity, bytes],
) -> None:
    """Check approval snapshots before local or remote publication changes.

    Args:
        accepted_results: Explicitly approved incoming records.
        accepted_predecessors: Review-time canonical digests or absence.
        sources: Current canonical bytes loaded from local storage.

    Raises:
        ValueError: If a canonical predecessor changed or was not inspected.
    """
    for identity in accepted_results:
        if accepted_predecessors is None or identity not in accepted_predecessors:
            raise ValueError("Canonical predecessor was not inspected; review again")
        content = sources.get(identity)
        observed = hashlib.sha256(content).hexdigest() if content is not None else None
        if observed != accepted_predecessors[identity]:
            raise ValueError("Canonical result changed since review; inspect again")


def _checkpoint_publication_inputs(
    *,
    pending_lines: list[str] | None,
    existing: dict[ResultIdentity, dict],
    source_bytes: dict[ResultIdentity, bytes],
    decisions: list[ConflictDecision],
) -> tuple[list[bytes], dict[ResultIdentity, bytes]]:
    """Select staged identities for the pre-mutation publication checkpoint.

    Args:
        pending_lines: Staged records supplied by the collector, if available.
        existing: Reconciled local result records.
        source_bytes: Exact bytes observed before local mutation.
        decisions: Explicit conflict decisions requiring evidence.

    Returns:
        Candidate bytes and matching predecessor bytes for every identity that
        the caller may mutate.
    """
    identities = {decision.evidence.identity for decision in decisions}
    if pending_lines is None:
        # Standalone publication may rewrite any loaded record, so checkpoint every
        # possible candidate rather than relying on a staging-file subset.
        identities.update(existing)
    else:
        identities.update(
            _staged_result_identities(lines=pending_lines, decisions=decisions)
        )

    records = [
        json.dumps(existing[identity], separators=(",", ":")).encode("utf-8")
        for identity in identities
        if identity in existing and not is_canary_record(existing[identity])
    ]
    sources = {
        identity: source_bytes[identity]
        for identity in identities
        if identity in source_bytes
    }
    return records, sources


def _staged_result_identities(
    *, lines: list[str], decisions: list[ConflictDecision]
) -> set[ResultIdentity]:
    """Return identities named by staged lines or explicit conflict evidence.

    Args:
        lines: Staged JSONL records requested for publication.
        decisions: Explicit decisions that must retain retry evidence.

    Returns:
        The staged and decision-bound result identities.
    """
    identities = {decision.evidence.identity for decision in decisions}
    for line in lines:
        if not line.strip():
            continue
        try:
            identity = _extract_identity_key(json.loads(line))
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
        if identity is not None:
            identities.add(identity)
    return identities


def _extract_identity_key(result: dict) -> ResultIdentity | None:
    """Extract the identity key from a result record.

    Args:
        result:
            The parsed result record.

    Returns:
        Identity tuple or None if extraction fails.
    """
    try:
        return identity_from_eee_record(result)
    except (ValueError, KeyError):
        return None


def _cleanup_stale_artefacts() -> None:
    """Remove stale ROOT-level RESULTS_DIR/*.jsonl artefacts."""
    for jsonl_file in RESULTS_DIR.glob("*.jsonl"):
        if jsonl_file.is_file():
            jsonl_file.unlink()
            logger.info(f"Removed stale artefact {jsonl_file}")


def _collect_model_conflicts(
    *,
    lines: list[str] | None,
    source_path: Path,
    local_records: list[tuple[Path, bytes, dict]] | None = None,
) -> dict[str, list[tuple[dict, dict]]]:
    """Inventory every local and incoming contender before prompting.

    Args:
        lines: Incoming JSONL lines already harvested, or None to read the staging file.
        source_path: Staging file used when incoming lines are not supplied.
        local_records: Optional output of parsed local files for reuse by the loader.

    Returns:
        Unresolved identity examples grouped by model for bounded prompts.
    """
    contenders: dict[ResultIdentity, list[dict]] = {}
    for path in sorted(RESULTS_DIR.glob("*/*.json")):
        try:
            content = path.read_bytes()
            record = json.loads(content)
        except (OSError, json.JSONDecodeError):
            continue
        if local_records is not None:
            local_records.append((path, content, record))
        if is_canary_record(record):
            continue
        identity = _extract_identity_key(record)
        if identity:
            contenders.setdefault(identity, []).append(record)

    if lines is None:
        if not source_path.exists():
            incoming_lines: list[str] = []
        else:
            incoming_lines = source_path.read_text(encoding="utf-8").splitlines()
    else:
        incoming_lines = lines
    for line in incoming_lines:
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if is_canary_record(record):
            continue
        identity = _extract_identity_key(record)
        if identity:
            contenders.setdefault(identity, []).append(record)
    return collect_model_conflicts(contenders=contenders)


def _load_existing_results(
    sources: dict[ResultIdentity, bytes],
    decisions: list[ConflictDecision],
    model_choices: dict[str, ConflictChoice] | None = None,
    model_conflicts: dict[str, list[tuple[dict, dict]]] | None = None,
    local_records: list[tuple[Path, bytes, dict]] | None = None,
) -> dict[ResultIdentity, dict]:
    """Load existing results and capture exact predecessor bytes in one pass.

    Args:
        sources: Output mapping for canonical or winning alias bytes.
        decisions: Collected explicit choices for durable publication.
        model_choices: Explicit model-wide conflict choices reused for this collection.
        model_conflicts: Complete conflict inventory for bounded model prompts.
        local_records: Parsed local files captured during conflict inventory.

    Returns:
        Dictionary mapping identity to record.

    """
    existing: dict[ResultIdentity, dict] = {}
    canonical_sources: dict[ResultIdentity, bytes] = {}
    winning_sources: dict[ResultIdentity, bytes] = {}
    files = local_records
    if files is None:
        files = []
        for json_file in sorted(RESULTS_DIR.glob("*/*.json")):
            if not json_file.is_file():
                continue
            try:
                content = json_file.read_bytes()
                record = json.loads(content)
            except (OSError, json.JSONDecodeError):
                logger.debug(f"Skipping unreadable file {json_file}")
                continue
            files.append((json_file, content, record))
    for json_file, content, record in tqdm(
        files, desc="Loading local results", unit="file"
    ):
        if is_canary_record(record):
            continue
        identity = _extract_identity_key(record)
        if not identity:
            continue
        if json_file == RESULTS_DIR / identity_to_path(identity):
            canonical_sources[identity] = content
        if identity not in existing:
            existing[identity] = record
            winning_sources[identity] = content
            continue

        current = existing[identity]
        decision = resolve_result_conflict(
            current=current,
            candidate=record,
            current_bytes=winning_sources[identity],
            candidate_bytes=content,
        )
        if decision.needs_choice:
            decision = resolve_result_interactively(
                current=current,
                candidate=record,
                current_bytes=winning_sources[identity],
                candidate_bytes=content,
                model_choices=model_choices,
                model_conflicts=(model_conflicts or {}).get(identity[0]),
            )
            decisions.append(decision)
        if decision.selected.value == "incoming" or (
            decision.reason is ConflictReason.IDENTICAL
            and json_file == RESULTS_DIR / identity_to_path(identity)
        ):
            existing[identity] = record
            winning_sources[identity] = content
    sources.update(winning_sources)
    sources.update(canonical_sources)
    return existing


def _process_new_results(
    new_results_path: Path,
    existing: dict[ResultIdentity, dict],
    *,
    decisions: list[ConflictDecision] | None = None,
    lines: list[str] | None = None,
    accepted_results: dict[ResultIdentity, str] | None = None,
    model_choices: dict[str, ConflictChoice] | None = None,
    model_conflicts: dict[str, list[tuple[dict, dict]]] | None = None,
) -> None:
    """Process new results from JSONL file and merge into existing.

    Args:
        new_results_path:
            Path to the JSONL file with new results.
        existing:
            Existing results dictionary (modified only after successful resolution).
        decisions (optional): Output list for explicit owner choices.
        lines (optional): Already harvested lines replacing the on-disk staging file.
        accepted_results (optional): Exact incoming records already chosen by the owner.
        model_choices (optional): Explicit model-wide choices reused from local aliases.
        model_conflicts (optional): Complete conflict inventory for bounded prompts.

    """
    if lines is None and not new_results_path.exists():
        logger.warning(f"Results file {new_results_path} does not exist.")
        return

    new_lines = (
        lines
        if lines is not None
        else new_results_path.read_text(encoding="utf-8").split("\n")
    )
    logger.info(f"Processing {len(new_lines):,} new result lines...")
    merged = existing.copy()

    for line_number, line in enumerate(new_lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            if is_canary_record(record):
                continue
            identity = _extract_identity_key(record)
            if not identity:
                logger.debug(f"Skipping line {line_number}: no identity")
                continue

            candidate_line = json.dumps(record, separators=(",", ":"))
            accepted = accepted_results.get(identity) if accepted_results else None
            if accepted is not None and accepted != candidate_line:
                continue
            if identity in merged:
                current = merged[identity]
                current_bytes = json.dumps(current, separators=(",", ":")).encode(
                    "utf-8"
                )
                candidate_bytes = candidate_line.encode("utf-8")
                decision = resolve_result_conflict(
                    current=current,
                    candidate=record,
                    current_bytes=current_bytes,
                    candidate_bytes=candidate_bytes,
                    choice=ConflictChoice.INCOMING if accepted is not None else None,
                )
                if decision.needs_choice:
                    decision = resolve_result_interactively(
                        current=current,
                        candidate=record,
                        current_bytes=current_bytes,
                        candidate_bytes=candidate_bytes,
                        model_choices=model_choices,
                        model_conflicts=(model_conflicts or {}).get(identity[0]),
                    )
                    if decisions is not None:
                        decisions.append(decision)
                if decision.selected == ConflictChoice.INCOMING:
                    merged[identity] = record
            else:
                merged[identity] = record
        except json.JSONDecodeError:
            logger.warning(f"Skipping invalid JSON line: {line[:80]}...")
    existing.clear()
    existing.update(merged)


def _upload_to_bucket(
    records: dict[ResultIdentity, dict],
    source_bytes: dict[ResultIdentity, bytes],
    decisions: list[ConflictDecision] | None = None,
    accepted_results: dict[ResultIdentity, str] | None = None,
    accepted_predecessors: dict[ResultIdentity, str | None] | None = None,
) -> bool:
    """Upload changed files to HF bucket using batch operation.

    Args:
        records:
            Reconciled identity-to-record candidates for publication.
        source_bytes:
            Exact original bytes indexed by result identity.
        decisions (optional): Explicit byte-bound owner choices.
        accepted_predecessors (optional): Canonical digests observed before approval,
            with None recording reviewed absence.
        accepted_results (optional): Exact incoming records accepted during review.

    Returns:
        True if upload succeeded, False otherwise.
    """
    try:
        candidate_bytes = [
            json.dumps(record, separators=(",", ":")).encode("utf-8")
            for identity, record in records.items()
            if not is_canary_record(record)
        ]
        sources = dict(source_bytes)
        token = os.environ.get("HF_TOKEN", "")
        publisher = CanonicalPublisher(
            api=t.cast(BucketApi, HfApi()), token=token, bucket=HF_RESULTS_BUCKET
        )
        with publisher.session() as session:
            decision_options = {"decisions": decisions} if decisions else {}
            session.prepare(
                records=candidate_bytes, sources=sources, **decision_options
            )
            session.publish(
                records=candidate_bytes,
                sources=sources,
                **decision_options,
                accepted_predecessors=accepted_predecessors,
                accepted_records={
                    identity: line.encode("utf-8")
                    for identity, line in (accepted_results or {}).items()
                },
            )
        logger.info(f"Published {len(candidate_bytes)} file(s) to {HF_RESULTS_BUCKET}.")
        return True
    except (HfHubHTTPError, RuntimeError, ValueError) as e:
        logger.error(f"Failed to publish to HF bucket: {e}")
        return False


def _validate_paths(existing: dict[ResultIdentity, dict]) -> None:
    """Validate path->identity mapping before mutation.

    Args:
        existing:
            Dictionary mapping identity to record.
    """
    path_to_identity: dict[Path, ResultIdentity] = {}
    for identity in existing:
        record_path = RESULTS_DIR / identity_to_path(identity)
        if record_path in path_to_identity:
            raise_on_collision(identity, path_to_identity[record_path])
        path_to_identity[record_path] = identity


def _write_changed_records(existing: dict[ResultIdentity, dict]) -> tuple[int, int]:
    """Write only records whose content changed.

    Args:
        existing:
            Dictionary mapping identity to record.

    Returns:
        Tuple of (records_written, records_unchanged).
    """
    records_written = 0
    records_unchanged = 0
    for identity, record in tqdm(
        existing.items(), desc="Writing changed results", unit="file"
    ):
        record_path = RESULTS_DIR / identity_to_path(identity)
        desired = json.dumps(record, separators=(",", ":"))
        try:
            if record_path.exists():
                try:
                    existing_content = json.loads(
                        record_path.read_text(encoding="utf-8")
                    )
                    if existing_content == record:
                        records_unchanged += 1
                        continue
                except ValueError:
                    pass
            record_path.parent.mkdir(parents=True, exist_ok=True)
            record_path.write_text(desired, encoding="utf-8")
            records_written += 1
        except (ValueError, OSError) as e:
            logger.warning(f"Failed to write record for {identity}: {e}")
    return records_written, records_unchanged


def verify_leaderboards() -> bool:
    """Verify that generated leaderboards look sane before deploying.

    Checks:
    - CSV files exist and are non-empty
    - Leaderboards have at least 100 ranked entries
    - Required columns are present
    - No obvious data corruption (e.g., NaN in critical fields)

    Leaderboards below the ranked-entry threshold are not published instead of
    failing the entire validation.

    Returns:
        True if validation completed and at least one CSV is publishable,
        False if critical errors occurred.
    """
    output_dir = REPO_ROOT / "src" / "frontend" / "csv"

    if not output_dir.exists():
        logger.error(f"Leaderboard output directory {output_dir} not found.")
        return False

    csv_files = list(output_dir.glob("*.csv"))
    if not csv_files:
        logger.error("No CSV files found in output directory.")
        return False

    leaderboard_stems = {
        csv_file.stem.removesuffix("_simplified") for csv_file in csv_files
    }
    skipped_count = 0
    for stem in tqdm(
        leaderboard_stems, desc="Checking publishable scopes", unit="scope"
    ):
        simplified_csv_path = output_dir / f"{stem}_simplified.csv"
        if leaderboard_should_be_shown(simplified_csv_path=simplified_csv_path):
            continue

        ranked_entries = count_ranked_entries(simplified_csv_path=simplified_csv_path)
        logger.warning(
            f"{stem}: Only {ranked_entries} ranked entries. "
            "Skipping publication (too few results)."
        )
        for path in (
            output_dir / f"{stem}.csv",
            simplified_csv_path,
            output_dir / f"{stem}.json",
        ):
            path.unlink(missing_ok=True)
        skipped_count += 1

    csv_files = list(output_dir.glob("*.csv"))
    logger.info(f"Found {len(csv_files)} publishable leaderboard CSV(s).")

    valid_count = 0
    for csv_file in tqdm(csv_files, desc="Validating leaderboard CSVs", unit="file"):
        try:
            with csv_file.open(mode="r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                rows = list(reader)

                # Check for critical columns
                # Some CSVs have HTML headers in row 0, actual headers in row 1
                # Re-read if HTML is present
                if rows and "rank" not in rows[0]:
                    # Re-read skipping HTML row
                    with csv_file.open(mode="r", encoding="utf-8") as f:
                        next(f)  # Skip HTML row
                        reader = csv.DictReader(f)  # Use row 1 as headers
                        rows = list(reader)

                if rows:
                    # Support both snake_case (simplified) and Title Case (full) formats
                    required_cols_snake = ["model", "mean_rank_score"]
                    required_cols_title = ["Model", "Rank score"]

                    missing_snake = [
                        col for col in required_cols_snake if col not in rows[0]
                    ]
                    missing_title = [
                        col for col in required_cols_title if col not in rows[0]
                    ]

                    # Must have at least one complete set
                    if missing_snake and missing_title:
                        logger.error(
                            f"{csv_file.name}: Missing required columns. "
                            f"Expected {required_cols_snake} or {required_cols_title}, "
                            f"got {list(rows[0].keys())[:5]}..."
                        )
                        return False

                    # Use whichever format is present
                    model_col = "model" if not missing_snake else "Model"

                    # Check for NaN/None in critical fields
                    nan_count = sum(
                        1
                        for row in rows
                        if not row.get(model_col)
                        or row.get(model_col) in ("NaN", "None", "")
                    )
                    if nan_count > 0:
                        msg = f"{csv_file.name}: {nan_count} rows missing {model_col}."
                        logger.error(msg)
                        return False

                logger.info(f"{csv_file.name}: {len(rows):,} rows OK")
                valid_count += 1
        except Exception as e:
            logger.error(f"{csv_file.name}: Failed to read: {e}")
            return False

    if skipped_count > 0:
        logger.info(
            f"Published {valid_count} leaderboard CSV(s), skipped {skipped_count} "
            "leaderboard(s) with too few results."
        )
    else:
        logger.info(f"All {valid_count} leaderboard CSVs passed sanity checks.")

    return valid_count > 0


if __name__ == "__main__":
    if CollectionRuntime.from_environment(root=REPO_ROOT) is not None:
        main()
    else:
        raise SystemExit(
            run_collection_runtime(
                root=Path(__file__).resolve().parents[2], args=[__file__, *sys.argv[1:]]
            )
        )
