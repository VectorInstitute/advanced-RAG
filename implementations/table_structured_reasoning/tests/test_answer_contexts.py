"""The reader's contexts: chunks to a character cap, and pages behind ranked chunks."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import answer_numeric  # noqa: E402
from aieng.advanced_rag.corpora.financebench import FinanceQuery  # noqa: E402


def query(pages=(2, 5)) -> FinanceQuery:
    return FinanceQuery("q1", "What is it?", "ACME_2022_10K", "metrics-generated", "", "$4812.00", pages, ())


def test_up_to_cap_keeps_whole_chunks_in_rank_order():
    chunks = [{"text": "a" * 40}, {"text": "b" * 40}, {"text": "c" * 40}]
    kept = answer_numeric.up_to_cap(chunks, cap=100)
    assert [c["text"][0] for c in kept] == ["a", "b"]
    assert len(answer_numeric.numbered(kept)) <= 100


def test_up_to_cap_always_keeps_the_first_chunk():
    assert len(answer_numeric.up_to_cap([{"text": "a" * 500}], cap=100)) == 1


@pytest.fixture
def filing(tmp_path, monkeypatch):
    pages = tmp_path / "ACME_2022_10K" / "pages"
    pages.mkdir(parents=True)
    for page in range(7):
        (pages / f"p{page:03d}.md").write_text(f"page {page} " + "x" * 90)
    covers = {f"ACME_2022_10K::{i:04d}": frozenset({p}) for i, p in enumerate([5, 1, 5, 3, 2])}
    monkeypatch.setitem(answer_numeric._PAGE_MAPS, "ACME_2022_10K", covers)
    return tmp_path


def test_expanded_pages_follow_rank_order_without_repeats(filing):
    ranked = [f"ACME_2022_10K::{i:04d}" for i in range(5)]
    text, shown = answer_numeric.expanded_pages(query(), ranked, filing)
    assert shown == ["ACME_2022_10K::p005", "ACME_2022_10K::p001", "ACME_2022_10K::p003", "ACME_2022_10K::p002"]
    assert text.startswith("[page 5]")


def test_expanded_pages_stop_at_the_cap(filing, monkeypatch):
    monkeypatch.setattr(answer_numeric, "GOLD_CHAR_CAP", 240)
    ranked = [f"ACME_2022_10K::{i:04d}" for i in range(5)]
    text, shown = answer_numeric.expanded_pages(query(), ranked, filing)
    assert len(shown) == 2 and len(text) <= 240


def test_pages_shown_reads_page_and_chunk_ids(filing):
    shown = ["ACME_2022_10K::p002", "ACME_2022_10K::0000", "ACME_2022_10K::0003"]
    assert answer_numeric.pages_shown(query(), shown, filing) == {2, 5, 3}
