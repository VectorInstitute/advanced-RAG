"""Check the cross-corpus helpers against the committed summaries."""

import json
import sys
from pathlib import Path

import pytest
from synthesis_lab import cross_corpus as cc


GRAPH_SUMMARY = cc.LAB / "outputs/evaluation/graphrag/summary.json"


def test_plans_cover_four_corpora_and_runner_choices():
    assert [p.name for p in cc.PLANS] == ["musique", "nq", "multihop-rag", "fintrac-test"]
    runner = (cc.LAB / "run_benchmark.py").read_text()
    for plan in cc.PLANS:
        assert f'"{plan.name}"' in runner


def test_benchmark_command_shape(tmp_path):
    out = tmp_path / "x.json"
    command = cc.benchmark_command("fintrac-test", "ircot", out, workers=2)
    assert command[0] == sys.executable and command[1].endswith("run_benchmark.py")
    assert command[2:] == [
        "--live", "--corpus", "fintrac-test", "--method", "ircot",
        "--per-category", "0", "--workers", "2", "--output", str(out),
    ]  # fmt: skip
    with pytest.raises(ValueError, match="ruling"):
        cc.benchmark_command("multihop-rag", "dense", out)
    ruled = cc.benchmark_command("multihop-rag", "dense", out, article_ruling=Path("r.json"))
    assert ruled[-2:] == ["--article-ruling", "r.json"] and "10" in ruled


def test_evaluation_command_lists_reports(tmp_path):
    command = cc.evaluation_command([Path("a.json"), Path("b.json")], tmp_path / "s.json")
    assert command[2:5] == ["--reports", "a.json", "b.json"]
    assert command[-2:] == ["--output", str(tmp_path / "s.json")]


def test_prerequisites_report_missing_inputs(tmp_path):
    status = cc.prerequisites(article_ruling=None, fintrac_snapshot=tmp_path / "none.json")
    assert status["musique"][0] and status["nq"][0]
    assert not status["multihop-rag"][0] and not status["fintrac-test"][0]


@pytest.mark.skipif(not GRAPH_SUMMARY.exists(), reason="committed graph summary not present")
def test_rows_from_committed_summary():
    summary = json.loads(GRAPH_SUMMARY.read_text())
    rows = cc.summary_rows(summary)
    methods = {(r["corpus"], r["method"]) for r in rows}
    assert ("MuSiQue", "hipporag2") in methods and ("NaturalQuestions", "ircot") in methods
    ircot = next(r for r in rows if r["corpus"] == "MuSiQue" and r["method"] == "ircot")
    assert ircot["questions"] == 1000 and 0.4 < ircot["token_f1"] < 0.6
    hop4 = cc.summary_rows(summary, group="4-hop")
    assert {r["corpus"] for r in hop4} == {"MuSiQue"}
    assert "2-hop" in cc.categories(summary) and "single-hop" in cc.categories(summary)
    comparisons = cc.comparison_rows(summary)
    best = next(c for c in comparisons if c["corpus"] == "MuSiQue" and c["method"] == "ircot")
    assert best["supported"] and best["f1_low"] > 0
    headroom = cc.headroom_rows(rows)
    assert all(h["rerank_headroom"] >= 0 for h in headroom)


def test_paired_answers_scores_live_answers_against_gold():
    reports = {
        "dense": {"records": [{"question_id": "a", "answer": "Oslo", "abstained": True}]},
        "ircot": {"records": [{"question_id": "a", "answer": "Oslo", "abstained": False}, {"question_id": "b"}]},
    }
    rows = cc.paired_answers(reports, gold={"a": ["Oslo"]})
    assert rows == [
        {
            "question_id": "a",
            "dense_answer": "Oslo",
            "dense_token_f1": 0.0,
            "ircot_answer": "Oslo",
            "ircot_token_f1": 1.0,
        }
    ]


def test_paired_answers_uses_stored_scores_for_exported_reports():
    reports = {"dense": {"records": [{"question_id": "a", "token_f1": 0.5}]}}
    assert cc.paired_answers(reports)[0]["dense_token_f1"] == 0.5


def test_fintrac_questions_load_by_id():
    questions = cc.fintrac_questions()
    assert questions["fintrac::x-01"]["category"] == "cross-doc"


def test_item_recall_rows_score_list_answers():
    questions = {
        "a": {"category": "aggregation", "items": ["LEGION", "Dolus"]},
        "b": {"category": "scenario", "items": ["cannabis"]},
        "c": {"category": "single-doc"},
    }
    reports = {
        "dense": {
            "records": [
                {"question_id": "a", "answer": "#LEGION only", "abstained": False},
                {"question_id": "b", "answer": "cannabis alert", "abstained": True},
                {"question_id": "c", "answer": "x", "abstained": False},
            ]
        }
    }
    rows = {r["category"]: r for r in cc.item_recall_rows(reports, questions)}
    assert rows["aggregation"]["item_recall"] == 0.5 and rows["aggregation"]["complete"] == 0.0
    assert rows["scenario"]["item_recall"] == 0.0  # abstained
    assert "single-doc" not in rows
