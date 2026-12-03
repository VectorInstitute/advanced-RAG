"""Check the committed FINTRAC questions and their RI #2 corpus loading."""

import json
from collections import Counter

import pytest
from aieng.advanced_rag.corpora import fintrac
from aieng.advanced_rag.corpora.musique import Passage
from synthesis_lab import corpora


PAYLOAD = json.loads((corpora.FINTRAC_DIR / "questions.json").read_text())
QUESTIONS = PAYLOAD["questions"]
TEST_PUBLICATIONS = set(PAYLOAD["split"]["test_publications"])
CATEGORIES = {"single-doc", "cross-doc", "aggregation", "scenario", "null"}


def test_question_ids_and_categories():
    ids = [q["id"] for q in QUESTIONS]
    assert len(ids) == len(set(ids)) and all(i.startswith("fintrac::") for i in ids)
    assert {q["category"] for q in QUESTIONS} == CATEGORIES
    assert {q["split"] for q in QUESTIONS} <= {"train", "test", "cross-split"}


def test_split_holds_out_whole_publications():
    for q in QUESTIONS:
        docs = set(q["documents"])
        if not docs:
            assert q["split"] in {"train", "test"}  # nulls are split by hash
        elif docs <= TEST_PUBLICATIONS:
            assert q["split"] == "test", q["id"]
        elif not docs & TEST_PUBLICATIONS:
            assert q["split"] == "train", q["id"]
        else:
            assert q["split"] == "cross-split", q["id"]
    assert 0.25 <= len(TEST_PUBLICATIONS) / 27 <= 0.4


def test_each_split_has_enough_multi_publication_questions():
    counts = Counter(q["split"] for q in QUESTIONS if q["category"] in {"cross-doc", "aggregation", "scenario"})
    assert counts["test"] >= 30 and counts["train"] >= 25


def test_evidence_matches_category():
    for q in QUESTIONS:
        documents = {e["document"] for e in q["evidence"]}
        assert sorted(documents) == q["documents"]
        if q["category"] == "null":
            assert q["answers"] == [] and q["evidence"] == [] and "answer_check" not in q
            continue
        assert q["answers"] and all(a.strip() for a in q["answers"])
        assert q["answer_check"] in {"span", "items", "title", "derived"}, q["id"]
        if q["answer_check"] in {"items", "title"}:
            assert q.get("items"), q["id"]
        if q["category"] in {"cross-doc", "aggregation"}:
            assert len(documents) >= 2, q["id"]
        if q["category"] == "single-doc":
            assert len(documents) == 1, q["id"]
        if q["category"] == "aggregation":
            assert len(q["items"]) >= 2, q["id"]


def test_anchors_are_short_locators_not_passages():
    # Anchors only locate evidence; long excerpts stay out of the repository.
    for q in QUESTIONS:
        for e in q["evidence"]:
            assert 1 <= len(e["anchor"].split()) <= 20, q["id"]


def test_missing_snapshot_explains_how_to_build(tmp_path):
    with pytest.raises(ValueError, match="build_fintrac_corpus.py"):
        corpora.load_fintrac("fintrac-test", snapshot=tmp_path / "absent.json")


def test_load_fintrac_excludes_nulls_and_records_provenance(tmp_path, monkeypatch):
    rows = [
        {"id": "fintrac::a", "split": "test", "category": "single-doc", "type": "lookup", "question": "Q?",
         "answers": ["Pomme"], "documents": ["operation/demo"],
         "evidence": [{"document": "operation/demo", "anchor": "project pomme"}]},
        {"id": "fintrac::b", "split": "train", "category": "single-doc", "type": "lookup", "question": "Q2?",
         "answers": ["x"], "documents": ["operation/demo"],
         "evidence": [{"document": "operation/demo", "anchor": "orchard"}]},
        {"id": "fintrac::n", "split": "test", "category": "null", "type": "null", "question": "Q3?",
         "answers": [], "documents": [], "evidence": []},
    ]  # fmt: skip
    folder = tmp_path / "fintrac"
    folder.mkdir()
    (folder / "questions.json").write_text(json.dumps({"version": "t", "questions": rows}))
    publication = fintrac.Publication("operation/demo", "u", "Demo", "Operational alert", ("Fraud",), "2030-01-01")
    passages = [Passage("fintrac::operation/demo::000", "Demo", "Project Pomme tracks orchard layering.")]
    snap = fintrac.Snapshot("2030-01-02T00:00:00+00:00", [publication], passages, {})
    snap.digests["operation/demo"] = fintrac.document_digest(passages)
    fintrac.write_snapshot(snap, tmp_path / "snapshot.json")
    (folder / "manifest.json").write_text(json.dumps(fintrac.manifest_from(snap)))
    monkeypatch.setattr(corpora, "FINTRAC_DIR", folder)

    loaded = corpora.load_fintrac("fintrac-test", snapshot=tmp_path / "snapshot.json")
    assert [q.question_id for q in loaded.questions] == ["fintrac::a"]
    assert loaded.questions[0].supporting_ids == ("fintrac::operation/demo::000",)
    assert loaded.provenance["split"] == "test"
    everything = corpora.load_fintrac("fintrac", snapshot=tmp_path / "snapshot.json")
    assert {q.question_id for q in everything.questions} == {"fintrac::a", "fintrac::b"}
