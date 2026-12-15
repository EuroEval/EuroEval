# /// script
# requires-python = ">=3.10,<4.0"
# dependencies = [
#     "datasets==3.5.0",
#     "huggingface-hub==0.24.0",
#     "requests==2.32.3",
# ]
# ///

"""Create the Swedish Riksdagen summarisation dataset (`riksdagen-summ-sv`).

Builds a 100% public-domain (CC0 / 9 § Swedish Copyright Act) Swedish abstractive
summarisation benchmark from the Sveriges Riksdag Open Data API
(https://data.riksdagen.se). Uses parliamentary committee reports (`bet`) and
government bills (`prop`) with temporally stratified splits (`train`: 1,024,
`val`: 256, `test`: 2,048).
"""

from __future__ import annotations

import concurrent.futures
import html as html_mod
import json
import random
import re
import time
import urllib.request
from typing import Any

from datasets import Dataset, DatasetDict, Split

HEADERS = {"User-Agent": "EuroEval-RiksdagenSumm-Builder/1.0"}

# Temporal split sessions (newest -> test, middle -> val, older -> train)
SPLIT_SESSIONS: dict[str, list[str]] = {
    "test": ["2025/26", "2024/25", "2023/24", "2022/23", "2021/22"],
    "val": ["2020/21", "2019/20"],
    "train": ["2018/19", "2017/18", "2016/17", "2015/16", "2014/15"],
}

TARGET_COUNTS: dict[str, int] = {"train": 1024, "val": 256, "test": 2048}

_STYLE_SCRIPT_RE = re.compile(
    r"<(style|script)[^>]*>.*?</\1>", flags=re.IGNORECASE | re.DOTALL
)
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_HEADING_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+)?"
    r"(utskottets överväganden|ärendet och dess beredning|skälen för regeringens förslag|"
    r"bakgrund och syfte|bakgrund|förslag till riksdagsbeslut)\s*$",
    flags=re.IGNORECASE,
)
_PROP_SUMMARY_HDR_RE = re.compile(
    r"^(?:\d+\s+)?propositionens huvudsakliga innehåll\s*$",
    flags=re.IGNORECASE,
)
_DOT_LEADER_RE = re.compile(r"\.{4,}|(?:\.\s){3,}")


def _fetch_text(url: str, timeout: int = 20) -> str:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def _clean_html(raw: str) -> str:
    s = _STYLE_SCRIPT_RE.sub(" ", raw)
    s = re.sub(r"</?(p|div|h[1-6]|li|br|tr)[^>]*>", "\n", s, flags=re.IGNORECASE)
    s = _TAG_RE.sub(" ", s)
    s = html_mod.unescape(s)
    lines = [_WS_RE.sub(" ", ln).strip() for ln in s.splitlines()]
    lines = [ln for ln in lines if ln]
    return "\n".join(lines)


def _list_docs(doktyp: str, rm: str, max_pages: int = 8) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for page in range(1, max_pages + 1):
        url = (
            f"https://data.riksdagen.se/dokumentlista/?doktyp={doktyp}"
            f"&rm={rm}&utformat=json&sz=100&p={page}"
        )
        try:
            data = json.loads(_fetch_text(url))
        except Exception:
            break
        docs = data.get("dokumentlista", {}).get("dokument") or []
        if isinstance(docs, dict):
            docs = [docs]
        if not docs:
            break
        out.extend(docs)
        if len(docs) < 100:
            break
    return out


def _looks_like_toc(text: str) -> bool:
    """Return True if a passage looks like a Table of Contents."""
    head = text[:1500]
    if _DOT_LEADER_RE.search(head):
        return True
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    first20 = lines[:20]
    if not first20:
        return True
    short_no_period = sum(
        1 for ln in first20 if len(ln) < 85 and not ln.endswith(".")
    )
    if len(first20) >= 12 and short_no_period >= 12:
        return True
    if any(
        ln.lower() in ("innehållsförteckning", "reservationer")
        for ln in first20[:10]
    ):
        return True
    return False


def _has_real_prose(lines: list[str], start_idx: int, window: int = 15) -> bool:
    """Verify that lines following a heading contain Swedish prose rather than a TOC."""
    chunk = [
        ln.strip()
        for ln in lines[start_idx + 1 : start_idx + 1 + window]
        if ln.strip()
    ]
    if len(chunk) < 3:
        return False
    joined = "\n".join(chunk)
    if _DOT_LEADER_RE.search(joined):
        return False
    prose_lines = sum(1 for ln in chunk if len(ln) >= 90 and "." in ln)
    return prose_lines >= 2


def _extract_prop_summary(lines: list[str]) -> str | None:
    """Extract 'Propositionens huvudsakliga innehåll' when API summary is boilerplate."""
    for i, ln in enumerate(lines):
        if _PROP_SUMMARY_HDR_RE.match(ln.strip()) and _has_real_prose(
            lines, i, window=8
        ):
            paras: list[str] = []
            total = 0
            for nxt in lines[i + 1 : i + 30]:
                s = nxt.strip()
                if not s:
                    continue
                if _DOT_LEADER_RE.search(s) or re.match(
                    r"^(innehållsförteckning|\d+\s+[A-ZÅÄÖ])", s, re.IGNORECASE
                ):
                    if total >= 150:
                        break
                    continue
                if re.match(r"^(Prop\.?\s+\d{4}/\d{2}:\d+|\d{1,3})$", s):
                    continue
                paras.append(s)
                total += len(s) + 1
                if total >= 850:
                    break
            candidate = " ".join(paras).strip()
            if len(candidate) >= 150:
                return candidate
    return None


def _extract_pair(doc: dict[str, Any]) -> dict[str, Any] | None:
    dok_id = (doc.get("dok_id") or "").strip()
    if not dok_id:
        return None
    raw_summary = _clean_html(doc.get("summary") or "")

    try:
        html_raw = _fetch_text(
            f"https://data.riksdagen.se/dokument/{dok_id}.html", timeout=20
        )
    except Exception:
        return None

    clean = _clean_html(html_raw)
    if len(clean) < 1200:
        return None
    lines = clean.splitlines()

    if "regeringen överlämnar denna proposition" in raw_summary.lower():
        prop_sum = _extract_prop_summary(lines)
        if not prop_sum:
            return None
        raw_summary = prop_sum

    if len(raw_summary) < 150 or len(raw_summary) > 1200:
        return None
    if len(raw_summary) > 850:
        cut = raw_summary[:850]
        last_dot = cut.rfind(".")
        if last_dot > 300:
            raw_summary = cut[: last_dot + 1].strip()

    body_line_idx: int | None = None
    for i, ln in enumerate(lines):
        if _HEADING_RE.match(ln.strip()) and _has_real_prose(lines, i):
            body_line_idx = i
            break
    if body_line_idx is None:
        return None

    body = "\n".join(lines[body_line_idx:])
    sum_prefix = raw_summary[:80].lower()
    if sum_prefix in body.lower():
        pos = body.lower().find(sum_prefix)
        body = body[pos + len(raw_summary) :].strip()

    if len(body) < 900:
        return None
    excerpt = body[:3200]
    last_dot = excerpt.rfind(".")
    if last_dot > 1000:
        excerpt = excerpt[: last_dot + 1].strip()

    if len(excerpt) < 900 or len(raw_summary) < 150:
        return None
    if _looks_like_toc(excerpt):
        return None
    if raw_summary[:60].lower() in excerpt.lower():
        return None
    if not any(ch in excerpt for ch in ("å", "ä", "ö", "Å", "Ä", "Ö")):
        return None

    return {
        "text": excerpt,
        "target_text": raw_summary,
        "dok_id": dok_id,
        "doc_type": doc.get("doktyp", ""),
        "rm": doc.get("rm", ""),
        "date": doc.get("datum", ""),
        "title": (doc.get("titel") or "").strip(),
        "url": f"https://www.riksdagen.se/sv/dokument-och-lagar/dokument/{dok_id}/",
    }


def _build_split(
    split_name: str, sessions: list[str], target_n: int
) -> list[dict[str, Any]]:
    t0 = time.time()
    candidates: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for rm in sessions:
        for doktyp in ("bet", "prop"):
            for d in _list_docs(doktyp, rm):
                did = d.get("dok_id")
                if did and did not in seen_ids and len(d.get("summary") or "") >= 150:
                    seen_ids.add(did)
                    candidates.append(d)
        if len(candidates) >= int(target_n * 1.6):
            break

    rng = random.Random(42)
    rng.shuffle(candidates)

    rows: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for item in ex.map(_extract_pair, candidates[: int(target_n * 1.5)]):
            if item is not None:
                rows.append(item)
                if len(rows) >= target_n:
                    break

    elapsed = time.time() - t0
    print(f"[{split_name}] Built {len(rows)}/{target_n} pairs in {elapsed:.1f}s")
    return rows


def main() -> None:
    """Build the Riksdagen summarisation dataset and push it to the Hugging Face Hub."""
    dataset = DatasetDict(
        {
            "train": Dataset.from_list(
                _build_split("train", SPLIT_SESSIONS["train"], TARGET_COUNTS["train"]),
                split=Split.TRAIN,
            ),
            "val": Dataset.from_list(
                _build_split("val", SPLIT_SESSIONS["val"], TARGET_COUNTS["val"]),
                split=Split.VALIDATION,
            ),
            "test": Dataset.from_list(
                _build_split("test", SPLIT_SESSIONS["test"], TARGET_COUNTS["test"]),
                split=Split.TEST,
            ),
        }
    )
    dataset.push_to_hub("naiss-se/riksdagen-summ-sv")


if __name__ == "__main__":
    main()
