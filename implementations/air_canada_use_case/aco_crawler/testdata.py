"""Loaders for the shipped FAQ test data under ``data/``.

Copied from ``evals/faq_retrieval`` in ac-cct-bravo-platform (see use_case_runbook.md).

* non-negotiable: hand-written FAQ questions with the answer and link customers
  must get. ``non_negotiables_FAQ.csv`` holds the originals; ``seeds_*.json`` and
  ``cases_*.jsonl`` are the same set expanded into EN/FR variants.
* silver (synthetic): an LLM wrote 2-6 questions per page from the page text, each
  with facts backed by a verbatim quote. ``pages.jsonl`` is the page text they came
  from, so the corpus and its questions travel together.

Two case shapes, both kept as shipped:

* silver ``cases.jsonl``: ``{"name", "inputs": {"question", "language"},
  "outputs": {"expected_urls", "facts"}, "metadata"}``.
* non-negotiable ``cases_*.jsonl`` / ``seeds_*.json``: flat rows with ``case_id``,
  ``question``, ``language``, ``expected_answer``, ``expected_links``,
  ``expected_facts`` and ``augmentation`` (original, paraphrase, ...).
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

DATA = Path(__file__).resolve().parent.parent / "data"
NON_NEGOTIABLE = DATA / "non_negotiable"
SILVER = DATA / "silver"

_URL_SPLIT = re.compile(r"[\s|;,]+")


def load_jsonl(path: Path | str) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_silver_cases() -> list[dict[str, Any]]:
    return load_jsonl(SILVER / "cases.jsonl")


def load_silver_pages() -> list[dict[str, Any]]:
    """The page text the silver questions were written from (the retrieval corpus)."""
    rows = load_jsonl(SILVER / "pages.jsonl")
    return [r for r in rows if "_meta" not in r]  # first line is run metadata


def load_non_negotiable_cases(name: str = "cases_2026-10-26.jsonl") -> list[dict[str, Any]]:
    return load_jsonl(NON_NEGOTIABLE / name)


def load_non_negotiable_seeds(name: str = "seeds_2026-10-26.json") -> list[dict[str, Any]]:
    return json.loads((NON_NEGOTIABLE / name).read_text(encoding="utf-8"))


def load_non_negotiable_csv(path: Path | str = NON_NEGOTIABLE / "non_negotiables_FAQ.csv") -> list[dict[str, Any]]:
    """The original CSV (category, question, expected_answer, expected_links)."""
    rows = []
    with Path(path).open(newline="", encoding="utf-8-sig") as fh:
        for index, raw in enumerate(csv.DictReader(fh), start=1):
            question = (raw.get("question") or "").strip()
            if not question:
                continue
            links = [u for u in _URL_SPLIT.split((raw.get("expected_links") or "").strip()) if u]
            rows.append({
                "seed_id": f"seed-{index:03d}",
                "category": (raw.get("category") or "").strip(),
                "question": question,
                "expected_answer": (raw.get("expected_answer") or "").strip(),
                "expected_links": links,
            })
    return rows
