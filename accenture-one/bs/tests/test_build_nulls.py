"""Offline tests for build_nulls.py: fakes stand in for the probe and the judge."""

from __future__ import annotations

import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_nulls as bn  # noqa: E402


@dataclass
class FakeChunk:
    chunk_id: str


@dataclass
class FakeHit:
    chunk: FakeChunk


class FakeProbe:
    def __init__(self):
        self.calls = []

    def search(self, question, *, method, k, scope):
        self.calls.append((method, scope))
        # Every call returns c1 plus one call-specific chunk, so the union dedups c1.
        return [FakeHit(FakeChunk("c1")), FakeHit(FakeChunk(f"{method}-{scope is None}"))]


def test_allocate_sums_and_matches_targets():
    assert bn.allocate(50, bn.TARGETS) == {"wrong_fiscal_year": 17, "unreported_line_item": 17, "nonexistent_segment": 16}
    assert sum(bn.allocate(90, bn.TARGETS).values()) == 90


def test_stratified_seeds_cover_40_plus_companies():
    companies = {f"q{i}": f"co{i % 45}" for i in range(150)}
    seeds = bn.stratified_seeds(companies, 90, seed=0)
    assert len(seeds) == len(set(seeds)) == 90
    assert len({companies[s] for s in seeds}) >= 40
    assert seeds == bn.stratified_seeds(companies, 90, seed=0)


def test_assign_types_matches_counts():
    counts = bn.allocate(90, bn.TARGETS)
    types = bn.assign_types([f"q{i}" for i in range(90)], counts)
    assert {t: sum(v == t for v in types.values()) for t in counts} == counts


def test_target_year_is_at_least_two_after_latest():
    for s in range(200):
        assert bn.target_year(2022, random.Random(s)) in (2024, 2025)


def test_year_validation():
    assert bn.check_rewritten_year("What was FY2022 revenue?", "What was FY2025 revenue?", 2025) is None
    assert bn.check_rewritten_year("What was FY2022 revenue?", "What was revenue?", 2025)
    assert bn.check_rewritten_year("What was FY2022 revenue?", "FY2022 vs FY2025 revenue?", 2025)


def test_segment_novelty():
    assert bn.segment_is_novel("Cloud Gaming", ["Safety and Industrial", "Health Care"])
    assert not bn.segment_is_novel("health care", ["Health Care"])
    assert not bn.segment_is_novel("", [])


def test_evidence_union_dedups_and_verify_uses_three_searches():
    probe = FakeProbe()
    cand = {"question": "q?", "company": "A"}
    out = bn.verify(cand, probe, lambda q, hits: {"answered": "no", "reason": ""}, ["A_2020", "A_2021"])
    assert [(m, s is None) for m, s in probe.calls] == [("dense", True), ("dense", False), ("bm25", False)]
    assert out["evidence_chunk_ids"] == ["c1", "dense-True", "dense-False", "bm25-False"]
    assert out["accepted"] is True


def test_kept_only_on_no():
    for answered, kept in [("no", True), ("yes", False), ("partly", False), ("maybe", False), (None, False)]:
        out = bn.verify({"question": "q"}, FakeProbe(), lambda q, h: {"answered": answered}, ["d"])
        assert out["accepted"] is kept
        assert kept or out["reject_reason"].startswith("judge_")


def test_judge_exception_rejects():
    def boom(q, h):
        raise RuntimeError("down")

    out = bn.verify({"question": "q"}, FakeProbe(), boom, ["d"])
    assert out["accepted"] is False and out["reject_reason"] == "judge_error"


def test_select_final_meets_quota_and_prefers_new_companies():
    accepted = [{"null_type": t, "company": f"co{i}", "id": f"{t}{i}"} for t in bn.TARGETS for i in range(30)]
    final = bn.select_final(accepted, bn.TARGETS)
    assert [sum(c["null_type"] == t for c in final) for t in bn.TARGETS] == [17, 17, 16]
    assert len({c["company"] for c in final}) == 30  # all companies seen before any repeat


def test_rows_and_combined_file(tmp_path):
    @dataclass
    class Q:
        query_id: str
        question: str = "q"
        doc_id: str = "d"
        category: str = "c"
        answer: str = "a"
        gold_pages: tuple = (1,)

    cand = {"question": "q", "doc_id": "d", "company": "A", "null_type": "wrong_fiscal_year", "seed_query_id": "s", "changed": {"field": "fiscal_year"}}
    nulls = [bn.null_row(i, cand) for i in range(1, 51)]
    rows = [bn.answerable_row(Q(f"a{i}"), "A") for i in range(150)] + nulls
    assert all(r["is_answerable"] is False and r["golden_answer"] == "" for r in nulls)
    assert {"null_type", "seed_query_id", "company", "changed"} <= nulls[0].keys()
    assert len({r["query_id"] for r in rows}) == 200
    path = tmp_path / "golden_dataset.jsonl"
    bn.write_jsonl(path, rows)
    assert len([json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]) == 200


def test_check_question():
    seed = "What was 3M's FY2022 income statement net income?"
    assert bn.check_question(seed, seed.upper(), "3M") == "unchanged_question"
    assert bn.check_question(seed, "What was the FY2025 net income?", "3M") == "company_dropped"
    assert bn.check_question(seed, "What does the filing say about 3M's FY2025 net income?", "3M").startswith("names_a_source")
    # "statement" is not a source word here, and one the seed used is allowed
    assert bn.check_question(seed, "What was 3M's FY2025 income statement net income?", "3M") is None


def test_drop_duplicates():
    kept, repeats = bn.drop_duplicates([{"question": "A  b?"}, {"question": "a b?"}, {"question": "c?"}])
    assert [c["question"] for c in kept] == ["A  b?", "c?"] and len(repeats) == 1
