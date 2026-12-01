"""The paired report scores ranks, character budgets, and paired differences."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paired_retrieval import outcome, paired_report  # noqa: E402


def ranking(first: int | None, lengths: list[int]) -> dict:
    return {
        "ranked": [f"c{i}" for i in range(len(lengths))],
        "lengths": lengths,
        "relevant_ranks": [] if first is None else [first],
        "relevant_count": 1,
    }


def test_outcome_at_k_and_within_budget():
    row = outcome(ranking(3, [1200, 1200, 1200, 1200]), k=10, budget=2400)
    assert row["hit_at_k"] and row["reciprocal_rank_at_k"] == pytest.approx(1 / 3)
    assert row["chunks_in_budget"] == 2 and not row["hit_in_budget"]


def test_smaller_chunks_reach_deeper_on_the_same_budget():
    row = outcome(ranking(4, [600] * 6), k=3, budget=2400)
    assert not row["hit_at_k"] and row["reciprocal_rank_at_k"] == 0.0
    assert row["chunks_in_budget"] == 4 and row["hit_in_budget"]


def test_a_question_with_no_relevant_chunk_ranked_misses_everything():
    row = outcome(ranking(None, [100] * 5), k=10, budget=12_000)
    assert row["first_relevant_rank"] is None
    assert not row["hit_at_k"] and not row["hit_in_budget"]


def runs(plain_firsts: list[int | None], aware_firsts: list[int | None]) -> dict:
    def one(firsts: list[int | None]) -> dict:
        per_query = {
            f"q{i}": {arm: ranking(first, [1200] * 20) for arm in ("bm25", "dense")} for i, first in enumerate(firsts)
        }
        return {"chunks": 100, "per_query": per_query}

    return {"plain": one(plain_firsts), "table_aware": one(aware_firsts)}


def test_paired_report_counts_discordant_questions():
    plain = [1, 1, 1, 1, 11, 11]
    aware = [1, 1, 11, 11, 11, 1]
    report = paired_report(runs(plain, aware), {f"q{i}": "metrics-generated" for i in range(6)})
    dense = report["arms"]["dense"]["at_k"]
    assert dense["only_plain_hits"] == 2 and dense["only_table_aware_hits"] == 1
    assert dense["plain_failure"] == pytest.approx(2 / 6, abs=1e-4)
    assert dense["table_aware_failure"] == pytest.approx(3 / 6, abs=1e-4)
    assert dense["failure_difference"]["difference"] == pytest.approx(1 / 6, abs=1e-4)
    assert (
        dense["failure_difference"]["low"]
        <= dense["failure_difference"]["difference"]
        <= dense["failure_difference"]["high"]
    )
    assert report["arms"]["dense"]["by_category"]["metrics-generated"]["queries"] == 6


def test_identical_arms_have_a_zero_difference_and_p_one():
    report = paired_report(runs([1, 11, 2], [1, 11, 2]), {})
    dense = report["arms"]["dense"]["at_k"]
    assert dense["mcnemar_p"] == 1.0
    assert dense["failure_difference"] == {"difference": 0.0, "low": 0.0, "high": 0.0, "excludes_zero": False}


def test_uneven_chunk_lengths_spend_whole_chunks_only():
    row = outcome(ranking(3, [600, 900, 400, 2000]), k=10, budget=2000)
    assert row["chunks_in_budget"] == 3 and row["chars_in_budget"] == 1900 and row["hit_in_budget"]


def test_chunkings_that_ranked_different_questions_are_refused():
    mismatched = runs([1, 2], [1, 2])
    del mismatched["table_aware"]["per_query"]["q1"]
    with pytest.raises(ValueError, match="cannot be paired"):
        paired_report(mismatched, {})


def test_the_report_names_each_ranking_by_digest():
    report = paired_report(runs([1, 2], [2, 1]), {})
    assert set(report["rankings"]) == {"plain", "table_aware"}
    assert all(len(d) == 64 for d in report["rankings"].values())
