"""Harvest validated EuroEval result records from evaluation issue comments."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from leaderboards.constants import MODEL_REQUEST_LABEL, REPO, RESULTS_DIR
from leaderboards.contamination_canary import is_canary_record
from leaderboards.result_identity import identity_from_eee_record

ROOT = Path(__file__).resolve().parents[2]
STAGING = ROOT / "new_results.jsonl"
MAX_DOWNLOAD = 8_000_000


def main() -> None:
    """Print one JSON report for preview or atomic write mode."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--issue-numbers", nargs="*", type=int)
    args = parser.parse_args()
    print(
        json.dumps(collect_results(write=args.write, issue_numbers=args.issue_numbers))
    )


def collect_results(  # noqa: PLR0912
    *, write: bool = False, issue_numbers: list[int] | None = None
) -> dict[str, object]:
    """Discover and optionally stage result comments; failures never partially write.

    Explicit issue numbers may select closed issues, but each must retain the
    model evaluation request label. Default discovery includes open labelled issues.

    Returns:
        Bounded counts, provenance, conflicts, and errors without bulk record data.

    Raises:
        ValueError: If GitHub returns an invalid response.
    """
    report: dict[str, object] = {
        "issues": [],
        "records": 0,
        "errors": [],
        "conflicts": [],
    }
    try:
        issues = _gh_json("issues?state=all&per_page=100")
        if not isinstance(issues, list):
            raise ValueError("GitHub issues response was not a list")
        selected = [
            item
            for item in issues
            if isinstance(item, dict) and _selected(item, issue_numbers)
        ]
        candidates: list[dict[str, object]] = []
        provenance: list[str] = []
        errors: list[str] = []
        for issue in selected:
            number = issue.get("number")
            if not isinstance(number, int):
                continue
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
                body = comment["body"]
                chunks = [body]
                for url in _attachment_urls(body):
                    try:
                        chunks.append(_download(url))
                    except Exception as exc:
                        errors.append(f"issue {number}: attachment failed: {exc}")
                for chunk in chunks:
                    parsed, failures = _records(chunk)
                    candidates.extend(parsed)
                    errors.extend(f"issue {number}: {failure}" for failure in failures)
                    provenance.extend(
                        [f"issue:{number}/comment:{comment.get('id')}" for _ in parsed]
                    )
        report["records"] = len(candidates)
        report["provenance"] = provenance[:100]
        report["errors"] = errors[:100]
        if errors:
            report["ok"] = False
            return report
        if write and _pipeline_active():
            report["ok"] = False
            report["errors"] = [
                "an active leaderboard pipeline was detected; refusing to stage"
            ]
            return report
        baseline = STAGING.read_bytes() if STAGING.exists() else b""
        existing = _parse_staging(baseline)
        canonical = _canonical_identities()
        by_key: dict[tuple[object, ...], dict[str, object]] = {}
        conflict_keys: set[tuple[object, ...]] = set()
        for record in [*existing, *candidates]:
            identity = identity_from_eee_record(record)
            if (
                identity[1] == "contamination-canary"
                or str(identity[1]).startswith("contamination-canary-")
                or is_canary_record(record)
            ):
                continue
            key = tuple(identity)
            previous = by_key.get(key) or canonical.get(key)
            if previous is not None and _fingerprint(previous) != _fingerprint(record):
                conflict_keys.add(key)
            by_key[key] = record
        report["conflicts"] = [list(key) for key in sorted(conflict_keys, key=str)][
            :100
        ]
        new_records = [
            record
            for record in candidates
            if tuple(identity_from_eee_record(record)) not in canonical
            or _fingerprint(record)
            != _fingerprint(canonical[tuple(identity_from_eee_record(record))])
        ]
        # Preserve existing lines byte-for-byte; append only semantic novelties.
        merged = list(existing)
        fingerprints = {_fingerprint(record) for record in merged}
        for record in new_records:
            digest = _fingerprint(record)
            if digest not in fingerprints:
                merged.append(record)
                fingerprints.add(digest)
        report["staged"] = len(merged) - len(existing)
        report["ok"] = True
        if write:
            if STAGING.exists() and STAGING.read_bytes() != baseline:
                report["ok"] = False
                report["errors"] = ["new_results.jsonl changed during collection"]
                return report
            payload = baseline
            if payload and not payload.endswith(b"\n"):
                payload += b"\n"
            additions = [record for record in merged[len(existing) :]]
            payload += b"".join(
                (json.dumps(item, separators=(",", ":")) + "\n").encode()
                for item in additions
            )
            fd, name = tempfile.mkstemp(prefix=".new_results.", dir=ROOT)
            try:
                with os.fdopen(fd, "wb") as stream:
                    stream.write(payload)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(name, STAGING)
            finally:
                if os.path.exists(name):
                    os.unlink(name)
            report["written"] = len(additions)
        return report
    except Exception as exc:
        report["ok"] = False
        report["errors"] = [str(exc)[:500]]
        return report


def _attachment_urls(text: str) -> list[str]:
    return list(dict.fromkeys(re.findall(r"https?://[^\s<>\])]+", text)))


def _canonical_identities() -> dict[tuple[object, ...], dict[str, object]]:
    records: dict[tuple[object, ...], dict[str, object]] = {}
    if RESULTS_DIR.exists():
        for path in RESULTS_DIR.rglob("*.json"):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                if (
                    isinstance(record, dict)
                    and _valid(record)
                    and not is_canary_record(record)
                ):
                    records.setdefault(tuple(identity_from_eee_record(record)), record)
            except (OSError, ValueError, json.JSONDecodeError):
                continue
    return records


def _valid(record: dict[str, object]) -> bool:
    try:
        identity_from_eee_record(record)
    except (ValueError, AttributeError, TypeError):
        return False
    for name in ("commercially_licensed", "open", "trained_from_scratch"):
        if name in record and not isinstance(record[name], bool):
            return False
    for key in ("model_info", "eval_library"):
        if not isinstance(record.get(key), dict):
            return False
    return isinstance(record.get("results"), (dict, list))


def _download(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in {
        "github.com",
        "raw.githubusercontent.com",
        "gist.githubusercontent.com",
    }:
        raise ValueError("unsupported attachment host")
    request = urllib.request.Request(
        url, headers={"User-Agent": "EuroEval-results-harvester"}
    )
    opener = urllib.request.build_opener(_NoRedirect())
    with opener.open(request, timeout=15) as response:
        if (
            response.status != 200
            or int(response.headers.get("Content-Length", "0") or 0) > MAX_DOWNLOAD
        ):
            raise ValueError("attachment response exceeds safety limits")
        data = response.read(MAX_DOWNLOAD + 1)
    if len(data) > MAX_DOWNLOAD:
        raise ValueError("attachment exceeds size limit")
    return data.decode("utf-8")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Reject redirects to prevent host allowlist bypass."""

    def redirect_request(
        self, req: object, fp: object, code: int, msg: str, headers: object, newurl: str
    ) -> None:
        del fp, newurl
        raise urllib.error.URLError("redirect rejected")


def _fingerprint(record: dict[str, object]) -> str:
    return hashlib.sha256(
        json.dumps(record, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _gh_json(endpoint: str) -> object:
    """Fetch every GitHub API page using gh authentication.

    Returns:
        The decoded GitHub response.
    """
    items: list[object] = []
    page = 1
    while True:
        result = subprocess.run(
            ["gh", "api", f"repos/{REPO}/{endpoint}", "-F", f"page={page}"],
            check=True,
            capture_output=True,
            text=True,
        )
        value = json.loads(result.stdout)
        if not isinstance(value, list):
            return value
        items.extend(value)
        if len(value) < 100:
            return items
        page += 1


def _parse_staging(data: bytes) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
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
        records.append(item)
    return records


def _pipeline_active() -> bool:
    """Detect known or obvious active leaderboard writers without touching them.

    Returns:
        Whether a likely pipeline or known live session exists.
    """
    try:
        sessions = subprocess.run(
            ["tmux", "list-sessions", "-F", "#{session_name}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if "euroeval-2320-leaderboards" in sessions.stdout.splitlines():
            return True
    except OSError:
        pass
    try:
        processes = subprocess.run(
            ["pgrep", "-af", "make (force-)?leaderboards|generate_leaderboards.py"],
            capture_output=True,
            text=True,
            check=False,
        )
        return any("pgrep -af" not in line for line in processes.stdout.splitlines())
    except OSError:
        return False


def _records(text: str) -> tuple[list[dict[str, object]], list[str]]:
    chunks = [text, *re.findall(r"```(?:json|jsonl)?\s*\n(.*?)```", text, re.S | re.I)]
    records: list[dict[str, object]] = []
    errors: list[str] = []
    seen: set[str] = set()
    for chunk in chunks:
        for candidate in (chunk, *chunk.splitlines()):
            try:
                value = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            values = value if isinstance(value, list) else [value]
            for item in values:
                if isinstance(item, dict) and _valid(item):
                    digest = _fingerprint(item)
                    if digest not in seen:
                        records.append(item)
                        seen.add(digest)
                elif isinstance(item, dict):
                    errors.append("JSON object is not a valid result record")
    return records, errors


def _selected(issue: dict[str, object], numbers: list[int] | None) -> bool:
    labels = issue.get("labels", [])
    has_label = isinstance(labels, list) and any(
        isinstance(label, dict) and label.get("name") == MODEL_REQUEST_LABEL
        for label in labels
    )
    if numbers is None:
        return (
            issue.get("state") == "open" and has_label and "pull_request" not in issue
        )
    return issue.get("number") in numbers and has_label and "pull_request" not in issue


if __name__ == "__main__":
    main()
