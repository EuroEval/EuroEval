"""Harvest validated EuroEval result records from evaluation issue comments."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import typing as t
import urllib.error
import urllib.parse
import urllib.request
from http.client import HTTPMessage
from pathlib import Path

from leaderboards.collection_runtime import writer_lock
from leaderboards.constants import (
    MODEL_REQUEST_LABEL,
    NEW_RESULTS_PATH,
    REPO,
    RESULTS_DIR,
)
from leaderboards.contamination_canary import is_canary_record
from leaderboards.eee_validation import is_eee_record
from leaderboards.records import plain_model_id
from leaderboards.result_conflicts import (
    ConflictChoice,
    ConflictReason,
    resolve_result_conflict,
)
from leaderboards.result_identity import identity_from_eee_record

ROOT = Path(__file__).resolve().parents[2]
MAX_DOWNLOAD = 8_000_000
ALLOWED_HOSTS = {
    "github.com",
    "raw.githubusercontent.com",
    "gist.githubusercontent.com",
}


def main() -> None:
    """Print one JSON report for preview or atomic write mode."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--issue-numbers", nargs="*", type=int)
    parser.add_argument("--exclude-models", nargs="*", default=[])
    args = parser.parse_args()
    print(
        json.dumps(
            collect_results(
                write=args.write,
                issue_numbers=args.issue_numbers,
                exclude_models=args.exclude_models,
            )
        )
    )


def collect_results(  # noqa: C901, PLR0912
    *,
    write: bool = False,
    issue_numbers: list[int] | None = None,
    repo_root: Path | None = None,
    exclude_models: list[str] | None = None,
) -> dict[str, object]:
    """Discover validated records and optionally atomically append new records.

    Args:
        write: Stage validated new records when true.
        issue_numbers: Optional explicit issue selection; every issue is fetched and
            validated independently rather than trusting discovery output.
        repo_root: Optional checkout root for staging and canonical results.
        exclude_models: Model IDs whose comment records must not be staged. Existing
            matching staged records fail closed and remain untouched.

    Returns:
        Bounded counts, source hashes, conflicts, and errors without bulk record data.

    Raises:
        ValueError: If an excluded model ID is empty.
    """
    excluded = {_model_base(model) for model in exclude_models or []}
    if any(not model for model in excluded):
        raise ValueError("excluded model IDs must be non-empty")
    root = repo_root or ROOT
    staging = root / "new_results.jsonl" if repo_root is not None else NEW_RESULTS_PATH
    results_dir = root / "results" if repo_root is not None else RESULTS_DIR
    baseline_exists = staging.exists()
    baseline = staging.read_bytes() if baseline_exists else b""
    baseline_stat = staging.stat() if baseline_exists else None
    report: dict[str, object] = {
        "issues": [],
        "records": 0,
        "errors": [],
        "conflicts": [],
        "excluded_models": sorted(excluded),
        "excluded_records": 0,
        "duplicates": 0,
    }
    try:
        _check_rate_limit()
        selected = _discover_issues(issue_numbers)
        candidates: list[dict[str, object]] = []
        sources: list[dict[str, object]] = []
        errors: list[str] = []
        canonical = _canonical_identities(results_dir)
        for issue in selected:
            number = issue["number"]
            report["issues"].append(number)  # type: ignore[union-attr]
            comments = _gh_json(f"issues/{number}/comments?per_page=100")
            if not isinstance(comments, list):
                errors.append(f"issue {number}: comments response was not a list")
                continue
            for comment in comments:
                if not isinstance(comment, dict) or not isinstance(
                    comment.get("body"), str
                ):
                    continue
                comment_id = comment.get("id", "unknown")
                body = comment["body"]
                sources_to_parse = [(f"issue:{number}/comment:{comment_id}", body)]
                for url in _attachment_urls(body):
                    try:
                        content = _download(url)
                        sources_to_parse.append((url, content))
                    except Exception as exc:
                        errors.append(
                            f"issue {number}: attachment failed: {str(exc)[:240]}"
                        )
                for source, text in sources_to_parse:
                    parsed, failures = _records(text)
                    errors.extend(f"issue {number}: {failure}" for failure in failures)
                    for record in parsed:
                        if _is_canary(record):
                            continue
                        intended_model = _issue_model(issue)
                        identity = _strict_identity(record)
                        canonical_record = canonical.get(tuple(identity))
                        if canonical_record is not None:
                            decision = resolve_result_conflict(
                                current=canonical_record, candidate=record
                            )
                            if (
                                decision.selected is ConflictChoice.STORED
                                and decision.reason
                                in {
                                    ConflictReason.IDENTICAL,
                                    ConflictReason.STORED_METADATA_SUPERSET,
                                }
                            ):
                                report["duplicates"] = int(report["duplicates"]) + 1
                                continue
                        if intended_model and _model_base(identity[0]) != _model_base(
                            intended_model
                        ):
                            errors.append(
                                f"issue {number}: record model does not "
                                "match issue model"
                            )
                            continue
                        if _model_base(identity[0]) in excluded:
                            report["excluded_records"] = (
                                int(report["excluded_records"]) + 1
                            )
                            continue
                        candidates.append(record)
                        sources.append(
                            {
                                "source": source,
                                "sha256": hashlib.sha256(text.encode()).hexdigest(),
                                "records": 1,
                            }
                        )
        report["records"] = len(candidates)
        report["provenance"] = sources[:100]
        if errors:
            report["errors"] = errors[:100]
            report["ok"] = False
            return report
        existing = _parse_staging(baseline)
        existing_excluded = sorted(
            {
                _model_base(_strict_identity(record)[0])
                for record in existing
                if _model_base(_strict_identity(record)[0]) in excluded
            }
        )
        if existing_excluded:
            report.update(
                ok=False,
                errors=[
                    "Existing staging contains excluded model(s): "
                    + ", ".join(existing_excluded)
                    + ". Resolve these records manually before continuing; "
                    "staging was left untouched."
                ],
                existing_excluded_models=existing_excluded,
            )
            return report
        conflict_keys: set[tuple[object, ...]] = set()
        fingerprints_by_key: dict[tuple[object, ...], set[str]] = {}
        for record in [*existing, *candidates]:
            key = tuple(_strict_identity(record))
            fingerprint = _fingerprint(record)
            fingerprints = fingerprints_by_key.setdefault(key, set())
            canonical_record = canonical.get(key)
            if canonical_record is not None:
                fingerprints.add(_fingerprint(canonical_record))
            if fingerprints and fingerprint not in fingerprints:
                conflict_keys.add(key)
            fingerprints.add(fingerprint)
        report["conflicts"] = [list(key) for key in sorted(conflict_keys, key=str)][
            :100
        ]
        # Conflicts remain visible to the existing resolver; never choose a winner.
        additions: list[dict[str, object]] = []
        seen_fingerprints: dict[tuple[object, ...], set[str]] = {}
        for record in existing:
            seen_fingerprints.setdefault(tuple(_strict_identity(record)), set()).add(
                _fingerprint(record)
            )
        for key, record in canonical.items():
            seen_fingerprints.setdefault(key, set()).add(_fingerprint(record))
        for record in candidates:
            key = tuple(_strict_identity(record))
            fingerprint = _fingerprint(record)
            known = seen_fingerprints.setdefault(key, set())
            if fingerprint not in known:
                additions.append(record)
                known.add(fingerprint)
        report["staged"] = len(additions)
        report["ok"] = True
        if write and additions:
            with writer_lock(root):
                failure = _write_records(
                    staging=staging,
                    additions=additions,
                    baseline=baseline,
                    baseline_exists=baseline_exists,
                    baseline_stat=baseline_stat,
                )
            if failure:
                report.update(ok=False, errors=[failure])
                return report
        if write:
            report["written"] = len(additions)
        return report
    except Exception as exc:
        report["ok"] = False
        report["errors"] = [str(exc)[:500]]
        return report


def _attachment_urls(text: str) -> list[str]:
    urls = re.findall(r"(?:https?|ftp)://[^\s<>\])]+", text)
    candidates = []
    for raw in urls:
        url = raw.rstrip(".,;:")
        parsed = urllib.parse.urlparse(url)
        result_file = parsed.path.lower().endswith((".json", ".jsonl"))
        attachment = "/user-attachments/files/" in parsed.path.lower()
        if result_file or (
            attachment and re.search(r"\.(json|jsonl)(?:$|[?#])", url, re.I)
        ):
            candidates.append(url)
    return list(dict.fromkeys(candidates))


def _canonical_identities(
    results_dir: Path,
) -> dict[tuple[object, ...], dict[str, object]]:
    records: dict[tuple[object, ...], dict[str, object]] = {}
    if results_dir.exists():
        for path in results_dir.rglob("*.json"):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                if (
                    isinstance(record, dict)
                    and _valid(record)
                    and not _is_canary(record)
                ):
                    records.setdefault(tuple(_strict_identity(record)), record)
            except (OSError, ValueError, json.JSONDecodeError):
                continue
    return records


def _is_canary(record: dict[str, object]) -> bool:
    identity = _strict_identity(record)
    return (
        identity[1] == "contamination-canary"
        or identity[1].startswith("contamination-canary-")
        or is_canary_record(record)
    )


def _strict_identity(
    record: dict[str, object],
) -> tuple[str, str, bool | None, bool | None]:
    identity = identity_from_eee_record(record)
    model, dataset, validation, few_shot = identity
    if (
        not isinstance(model, str)
        or not model.strip()
        or not isinstance(dataset, str)
        or not dataset.strip()
    ):
        raise ValueError("result identity model and dataset must be non-empty strings")
    eval_library = record.get("eval_library")
    if not isinstance(eval_library, dict):
        raise ValueError("result eval_library must be an object")
    details = eval_library.get("additional_details")
    if (
        not isinstance(details, dict)
        or "validation_split" not in details
        or "few_shot" not in details
        or (validation is not None and type(validation) is not bool)
        or (few_shot is not None and type(few_shot) is not bool)
    ):
        raise ValueError(
            "result identity split and few_shot must be explicit booleans or null"
        )
    return model, dataset, validation, few_shot


def _valid(record: dict[str, object]) -> bool:
    try:
        _strict_identity(record)
    except (ValueError, AttributeError, TypeError, KeyError):
        return False
    if not isinstance(record.get("model_info"), dict) or not isinstance(
        record.get("eval_library"), dict
    ):
        return False
    if not is_eee_record(record):
        return False
    evaluation_results = record.get("evaluation_results")
    if not isinstance(evaluation_results, list) or not evaluation_results:
        return False
    if not all(
        isinstance(result, dict)
        and isinstance(result.get("evaluation_name", result.get("label")), str)
        and bool(result.get("evaluation_name", result.get("label")).strip())
        and isinstance(
            result.get("score_details", {}).get("score")
            if isinstance(result.get("score_details"), dict)
            else result.get("score"),
            (int, float),
        )
        and not isinstance(
            result.get("score_details", {}).get("score")
            if isinstance(result.get("score_details"), dict)
            else result.get("score"),
            bool,
        )
        for result in evaluation_results
    ):
        return False
    metadata = record.get("model_info", {}).get("additional_details", {})
    if not isinstance(metadata, dict):
        return False
    for details in (
        record,
        metadata,
        record.get("eval_library", {}).get("additional_details", {}),
    ):
        if not isinstance(details, dict):
            return False
        for name in ("commercially_licensed", "open", "trained_from_scratch"):
            if name in details and not isinstance(details[name], bool):
                return False
    return True


def _check_rate_limit() -> None:
    limit = _gh_json("rate_limit")
    core = limit.get("resources", {}).get("core", {}) if isinstance(limit, dict) else {}
    if not isinstance(core, dict) or not isinstance(core.get("remaining"), int):
        raise ValueError("could not verify GitHub API rate limit")
    if core["remaining"] < 1:
        raise ValueError("GitHub API rate limit is exhausted")


def _gh_json(endpoint: str) -> object:
    """Fetch GitHub API pages through authenticated gh with an explicit GET.

    Returns:
        The decoded API response, with list responses joined across pages.
    """
    items: list[object] = []
    page = 1
    while True:
        result = subprocess.run(
            [
                "gh",
                "api",
                "--method",
                "GET",
                endpoint if endpoint == "rate_limit" else f"repos/{REPO}/{endpoint}",
                "-F",
                f"page={page}",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        value = json.loads(result.stdout)
        if not isinstance(value, list):
            return value
        items.extend(value)
        if len(value) < 100:
            return items
        page += 1


def _discover_issues(numbers: list[int] | None) -> list[dict[str, object]]:
    if numbers is None:
        issues = _gh_json(
            f"issues?state=open&labels={urllib.parse.quote(MODEL_REQUEST_LABEL)}&per_page=100"
        )
        if not isinstance(issues, list):
            raise ValueError("GitHub issues response was not a list")
        return [
            item for item in issues if isinstance(item, dict) and _selected(item, None)
        ]
    selected: list[dict[str, object]] = []
    for number in dict.fromkeys(numbers):
        if number <= 0:
            raise ValueError(f"invalid issue number: {number}")
        issue = _gh_json(f"issues/{number}")
        if not isinstance(issue, dict) or issue.get("number") != number:
            raise ValueError(f"issue {number} was not found")
        if "pull_request" in issue or not _has_label(issue):
            raise ValueError(f"issue {number} is unlabelled or is a pull request")
        selected.append(issue)
    return selected


def _has_label(issue: dict[str, object]) -> bool:
    labels = issue.get("labels", [])
    return isinstance(labels, list) and any(
        isinstance(label, dict) and label.get("name") == MODEL_REQUEST_LABEL
        for label in labels
    )


def _selected(issue: dict[str, object], numbers: list[int] | None) -> bool:
    return (
        "pull_request" not in issue
        and _has_label(issue)
        and (numbers is not None or issue.get("state") == "open")
    )


def _download(url: str) -> str:
    url = _normalise_attachment(url)
    for _ in range(5):
        request = urllib.request.Request(
            url, headers={"User-Agent": "EuroEval-results-harvester"}
        )
        try:
            opener = urllib.request.build_opener(_SafeRedirect())
            with opener.open(request, timeout=15) as response:
                if (
                    response.status != 200
                    or int(response.headers.get("Content-Length", "0") or 0)
                    > MAX_DOWNLOAD
                ):
                    raise ValueError("attachment response exceeds safety limits")
                data = response.read(MAX_DOWNLOAD + 1)
                if len(data) > MAX_DOWNLOAD:
                    raise ValueError("attachment exceeds size limit")
                return data.decode("utf-8", errors="strict")
        except urllib.error.HTTPError as exc:
            if exc.code not in {301, 302, 303, 307, 308} or not exc.headers.get(
                "Location"
            ):
                raise
            url = _normalise_attachment(
                urllib.parse.urljoin(url, exc.headers["Location"]), allow_cdn=True
            )
    raise ValueError("too many attachment redirects")


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    """Permit bounded redirects only to approved GitHub attachment hosts."""

    max_redirections = 5

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: t.IO[bytes],
        code: int,
        msg: str,
        headers: HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        _normalise_attachment(newurl, allow_cdn=True)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _normalise_attachment(url: str, *, allow_cdn: bool = False) -> str:
    parsed = urllib.parse.urlsplit(url)
    if (
        parsed.scheme != "https"
        or parsed.username
        or parsed.password
        or parsed.port not in (None, 443)
    ):
        raise ValueError("unsafe attachment URL")
    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_HOSTS and not (
        allow_cdn and host.endswith(".githubusercontent.com")
    ):
        raise ValueError("unsupported result attachment host")
    if host == "github.com" and "/blob/" in parsed.path:
        prefix, rest = parsed.path.split("/blob/", 1)
        url = urllib.parse.urlunsplit(
            ("https", "raw.githubusercontent.com", f"{prefix}/{rest}", parsed.query, "")
        )
    return url


def _fingerprint(record: dict[str, object]) -> str:
    return hashlib.sha256(
        json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _issue_model(issue: dict[str, object]) -> str | None:
    body = issue.get("body", "")
    title = issue.get("title", "")
    text = "\n".join(value for value in (body, title) if isinstance(value, str))
    match = re.search(
        r"(?:model(?:\s+id)?|model_id)\s*[:=]\s*['\"`]?([^\s'\"`]+)", text, re.I
    )
    if match is None:
        match = re.search(
            r"^#{1,4}\s*model(?:\s+id)?\s*\n+\s*([^\s]+)", text, re.I | re.M
        )
    return match.group(1).rstrip(".,)") if match else None


def _model_base(model_id: str) -> str:
    """Return the revision-free model name used for exclusion comparisons."""
    plain_id = plain_model_id(model_id).strip()
    return re.split(r"[@#]", plain_id, maxsplit=1)[0].casefold()


def _parse_staging(data: bytes) -> list[dict[str, object]]:
    records = []
    for line_number, line in enumerate(data.decode("utf-8").splitlines(), start=1):
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"existing staging line {line_number} is invalid JSON"
            ) from exc
        if not isinstance(item, dict) or not _valid(item):
            raise ValueError(
                f"existing staging line {line_number} is not a result record"
            )
        if not _is_canary(item):
            records.append(item)
    return records


def _records(text: str) -> tuple[list[dict[str, object]], list[str]]:
    blocks = re.findall(r"```(?:json|jsonl)?\s*\n(.*?)```", text, re.S | re.I)
    candidates = blocks if blocks else [text.strip()]
    records: list[dict[str, object]] = []
    errors: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        if not candidate:
            continue
        value: object | None = None
        try:
            value = json.loads(candidate)
            items = value if isinstance(value, list) else [value]
        except json.JSONDecodeError:
            if not blocks and not _looks_like_json(candidate):
                continue
            # JSONL requires each non-empty line to be a complete object record.
            items = []
            line_errors: list[str] = []
            for line_number, line in enumerate(candidate.splitlines(), start=1):
                if not line.strip():
                    continue
                try:
                    parsed = json.loads(line)
                    if not isinstance(parsed, dict):
                        raise ValueError("line is not an object")
                    items.append(parsed)
                except (json.JSONDecodeError, ValueError):
                    line_errors.append(
                        f"malformed result JSON/JSONL at line {line_number}"
                    )
            if line_errors:
                errors.extend(line_errors)
                continue
        # Accept the established EEE envelope shape as well as direct records.
        if (
            isinstance(value, dict)
            and isinstance(value.get("results"), list)
            and isinstance(value.get("metadata"), dict)
        ):
            items = value["results"]
        for item in items:
            if not isinstance(item, dict) or not _valid(item):
                errors.append("JSON candidate is not a valid result record")
                continue
            digest = _fingerprint(item)
            if digest not in seen:
                records.append(item)
                seen.add(digest)
    return records, errors


def _looks_like_json(text: str) -> bool:
    return text.lstrip().startswith(("{", "["))


def _write_records(
    *,
    staging: Path,
    additions: list[dict[str, object]],
    baseline: bytes,
    baseline_exists: bool,
    baseline_stat: os.stat_result | None,
) -> str | None:
    """Append novel records without replacing or recreating manual staging bytes.

    Args:
        staging: Manual JSONL staging path.
        additions: Novel records to append.
        baseline: Bytes observed before harvesting.
        baseline_exists: Whether staging existed at discovery time.
        baseline_stat: File identity observed with the baseline.

    Returns:
        A refusal reason, or ``None`` after a successful append.
    """
    if _pipeline_active():
        return "an active leaderboard pipeline was detected; refusing to stage"
    if not _same_file(staging, baseline_exists, baseline, baseline_stat):
        return "new_results.jsonl changed during collection"

    flags = os.O_RDWR | os.O_APPEND
    if not baseline_exists:
        flags |= os.O_CREAT | os.O_EXCL
    try:
        fd = os.open(staging, flags, 0o666)
    except FileExistsError:
        return "new_results.jsonl was created during collection"
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        opened = os.fstat(fd)
        try:
            current_stat = staging.stat()
        except FileNotFoundError:
            return "new_results.jsonl was deleted during collection"
        if (opened.st_dev, opened.st_ino) != (current_stat.st_dev, current_stat.st_ino):
            return "new_results.jsonl was replaced during collection"
        if baseline_exists and (
            baseline_stat is None
            or (opened.st_dev, opened.st_ino)
            != (baseline_stat.st_dev, baseline_stat.st_ino)
            or os.pread(fd, opened.st_size, 0) != baseline
        ):
            return "new_results.jsonl changed during collection"
        if not baseline_exists and opened.st_size:
            return "new_results.jsonl changed during collection"
        if _pipeline_active():
            return "an active leaderboard pipeline was detected; refusing to stage"
        prefix = b"\n" if baseline and not baseline.endswith(b"\n") else b""
        payload = prefix + b"".join(
            (json.dumps(item, separators=(",", ":")) + "\n").encode()
            for item in additions
        )
        try:
            written = os.write(fd, payload)
            if written != len(payload):
                return (
                    "new_results.jsonl append was incomplete; manual review is required"
                )
            os.fsync(fd)
        except OSError as error:
            return f"new_results.jsonl append failed: {error}"
        try:
            path_stat = staging.stat()
        except FileNotFoundError:
            return (
                "new_results.jsonl was deleted during append; inspect staging manually"
            )
        if (path_stat.st_dev, path_stat.st_ino) != (opened.st_dev, opened.st_ino):
            return (
                "new_results.jsonl was replaced during append; inspect staging manually"
            )
        return None
    finally:
        os.close(fd)


def _pipeline_active() -> bool:
    """Fail closed when tmux or process inspection cannot be trusted.

    Returns:
        Whether a likely leaderboard pipeline or inspection failure was detected.
    """
    try:
        sessions = subprocess.run(
            ["tmux", "list-sessions", "-F", "#{session_name}"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        if sessions.returncode not in (0, 1):
            return True
        if sessions.returncode == 0 and sessions.stdout.strip():
            # Session names alone are not proof; inspect every process regardless.
            pass
        processes = subprocess.run(
            [
                "pgrep",
                "-af",
                "make (force-)?leaderboards|generate_leaderboards.py|"
                "collect_evaluation_results.py",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        if processes.returncode not in (0, 1):
            return True
        return any("pgrep -af" not in line for line in processes.stdout.splitlines())
    except (OSError, subprocess.SubprocessError):
        return True


def _same_file(
    staging: Path, existed: bool, baseline: bytes, previous_stat: os.stat_result | None
) -> bool:
    if staging.exists() != existed:
        return False
    if not existed:
        return True
    current = staging.stat()
    return (
        staging.read_bytes() == baseline
        and previous_stat is not None
        and (current.st_ino, current.st_mtime_ns)
        == (previous_stat.st_ino, previous_stat.st_mtime_ns)
    )


if __name__ == "__main__":
    main()
