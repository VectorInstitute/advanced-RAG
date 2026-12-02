"""FINTRAC page extraction, chunking, manifest drift, and anchor resolution.

Fixtures imitate the Web Experience Toolkit markup the live pages use, with
invented text, so the tests need no network and carry no publication content.
"""

import json

import pytest
from aieng.advanced_rag.corpora.musique import Passage

from aieng.advanced_rag.corpora import fintrac


INDEX = json.dumps(
    {
        "data": [
            {
                "Topic(s)": "Fraud; Money services businesses",
                "Title of publication": "<a href='/intel/operation/demo-eng'>Demo alert on invented fraud</a>",
                "Type of publication": "Operational alert",
                "Date published": "2030-01-02",
            },
            {
                "Topic(s)": "Sanctions evasion",
                "Title of publication": "<a href='/intel/bulletins/other-eng'>Other bulletin</a>",
                "Type of publication": "Special bulletin",
                "Date published": "2031-05-06",
            },
        ]
    }
).encode()

PAGE = """<!DOCTYPE html><html><head><title>x</title></head><body>
<nav><p>Menu text that must not appear</p></nav>
<main property="mainContentOfPage" class="container">
<h1 id="wb-cont">Operational alert: Invented fraud</h1>
<p>Reference number: DEMO-2030-OA001<br />January 2030</p>
<div class="row"><div class="col-md-6"><a class="gc-dwnld-lnk" href="x.pdf">
<div class="well gc-dwnld"><p>Invented alert (PDF version, 10 KB)</p></div></a></div></div>
<p>The invented scheme moves funds through orchard cooperatives<sup id="fn1-rf"><a class="fn-lnk" href="#fn1"><span class="wb-inv"> Footnote </span>1</a></sup> in three provinces.</p>
<h2>Project Pomme</h2>
<aside class="col-md-6 pull-right well"><p>Project Pomme is led by the Example Credit Union and supported by FINTRAC.</p></aside>
<p>Launched in 2029, the project tracks fruit-based layering.</p>
<h2>Indicators</h2>
<h3>Indicators relating to transactions</h3>
<ul>
  <li>Schemes involving fruit invoices, including the following:
    <ul><li>Phantom apples: paying for apples that never ship.</li>
        <li>Pear structuring: deposits just under the threshold.</li></ul>
  </li>
  <li>Use of the keyword &#35;orchard in reports.</li>
</ul>
<h2>Contact FINTRAC</h2>
<ul><li>Telephone: 1-800-000-0000</li></ul>
<aside class="wb-fnote" role="note"><dl><dt>Footnote 1</dt><dd id="fn1"><p>Footnote text that must not appear.</p></dd></dl></aside>
<div class="pagedetails"><dl id="wb-dtmd"><dt>Date Modified:</dt><dd><time>2030-01-03</time></dd></dl></div>
</main>
<footer><p>Footer text that must not appear</p></footer>
</body></html>"""


def _publication() -> fintrac.Publication:
    return next(p for p in fintrac.parse_index(INDEX) if p.slug == "operation/demo")


def test_index_parses_metadata_and_slugs():
    pubs = fintrac.parse_index(INDEX)
    assert [p.slug for p in pubs] == ["bulletins/other", "operation/demo"]
    demo = pubs[1]
    assert demo.url == "https://fintrac-canafe.canada.ca/intel/operation/demo-eng"
    assert demo.topics == ("Fraud", "Money services businesses")
    assert demo.kind == "Operational alert" and demo.published == "2030-01-02"


def test_index_rejects_duplicate_and_foreign_links():
    row = json.loads(INDEX)["data"][0]
    with pytest.raises(ValueError, match="duplicate"):
        fintrac.parse_index(json.dumps({"data": [row, row]}).encode())
    with pytest.raises(ValueError, match="unexpected"):
        fintrac.slug_for("https://example.com/intel/x-eng")


def test_extraction_keeps_content_and_drops_furniture():
    title, sections = fintrac.extract_sections(PAGE)
    assert title == "Operational alert: Invented fraud"
    assert [s.heading for s in sections] == ["Overview", "Project Pomme", "Indicators"]
    text = "\n".join(line for s in sections for line in s.lines)
    assert "DEMO-2030-OA001 January 2030" in text  # <br> becomes a space
    assert "orchard cooperatives in three provinces" in text  # footnote marker removed
    assert "Example Credit Union" in text  # aside.well callouts are content
    assert "Phantom apples" in text and "#orchard" in text
    for absent in (
        "Menu text",
        "PDF version",
        "Footnote text",
        "Date Modified",
        "Telephone",
        "Footer text",
    ):
        assert absent not in text


def test_nested_list_items_become_separate_lines():
    _, sections = fintrac.extract_sections(PAGE)
    lines = {s.heading: s.lines for s in sections}["Indicators"]
    assert lines[0] == "Indicators relating to transactions"
    assert lines[1] == "Schemes involving fruit invoices, including the following:"
    assert lines[2].startswith("Phantom apples")


def test_chunking_ids_titles_and_limit():
    title, sections = fintrac.extract_sections(PAGE)
    passages = fintrac.chunk_sections(_publication(), title, sections, limit=80)
    assert [p.passage_id for p in passages] == [
        f"fintrac::operation/demo::{i:03d}" for i in range(len(passages))
    ]
    assert all(len(p.text) <= 80 for p in passages)
    assert passages[0].title == title
    assert any(p.title == f"{title} - Indicators" for p in passages)


def test_long_lines_split_at_sentences():
    long = " ".join(f"Sentence number {i} is here." for i in range(40))
    pieces = fintrac._split_long(long, 100)
    assert all(len(p) <= 100 for p in pieces) and " ".join(pieces) == long


def test_page_without_main_content_is_rejected():
    with pytest.raises(ValueError):
        fintrac.extract_sections("<html><body><p>no main</p></body></html>")


def test_normalize_folds_typography():
    assert (
        fintrac.normalize("Canada’s  “fee” – Montréal") == 'canada\'s "fee" - montréal'
    )


def _snapshot() -> fintrac.Snapshot:
    pages = {fintrac.INDEX_URL: INDEX, _publication().url: PAGE.encode()}
    return fintrac.build_snapshot(
        download=pages.__getitem__, delay_seconds=0, slugs={"operation/demo"}
    )


def test_snapshot_round_trip_and_manifest(tmp_path):
    snap = _snapshot()
    path = tmp_path / "snapshot.json"
    fintrac.write_snapshot(snap, path)
    again = fintrac.read_snapshot(path)
    assert again.passages == snap.passages and again.digests == snap.digests
    manifest = fintrac.manifest_from(snap)
    assert manifest["documents"][0]["passages"] == len(snap.passages)
    # The manifest is committed, so it must carry no article text.
    assert "Phantom apples" not in json.dumps(manifest)
    assert fintrac.check_against_manifest(snap, manifest) == []


def test_manifest_drift_is_refused_unless_allowed():
    snap = _snapshot()
    manifest = fintrac.manifest_from(snap)
    manifest["documents"][0]["text_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="changed"):
        fintrac.check_against_manifest(snap, manifest)
    assert fintrac.check_against_manifest(snap, manifest, allow_drift=True) == [
        "operation/demo"
    ]


def _question_file(tmp_path, evidence, answers=("Example Credit Union",)):
    path = tmp_path / "q.json"
    rows = [
        {
            "id": "fintrac::t-1",
            "split": "test",
            "category": "single-doc",
            "type": "lookup",
            "question": "Who leads Project Pomme?",
            "answers": list(answers),
            "documents": sorted({d for d, _ in evidence}),
            "evidence": [{"document": d, "anchor": a} for d, a in evidence],
        },
        {
            "id": "fintrac::n-1",
            "split": "train",
            "category": "null",
            "type": "null",
            "question": "Who leads Project Prune?",
            "answers": [],
            "documents": [],
            "evidence": [],
        },
    ]
    path.write_text(json.dumps({"version": "t", "questions": rows}))
    return path


def test_questions_resolve_anchors_to_passages(tmp_path):
    snap = _snapshot()
    path = _question_file(
        tmp_path, [("operation/demo", "led by the  Example Credit Union")]
    )
    questions = fintrac.load_questions(path, snap.passages)
    answerable = questions[0]
    holder = next(p for p in snap.passages if "Example Credit Union" in p.text)
    assert answerable.supporting_ids == (holder.passage_id,)
    assert questions[1].supporting_ids == () and not questions[1].is_answerable
    assert [
        q.question_id for q in fintrac.load_questions(path, snap.passages, split="test")
    ] == ["fintrac::t-1"]
    assert len(fintrac.load_questions(path, snap.passages, include_null=False)) == 1


def test_unresolved_anchor_names_the_question(tmp_path):
    snap = _snapshot()
    path = _question_file(
        tmp_path, [("operation/demo", "text that is not on the page")]
    )
    with pytest.raises(ValueError, match="fintrac::t-1"):
        fintrac.load_questions(path, snap.passages)


def test_anchor_across_a_sentence_split_returns_both_passages():
    passages = [
        Passage("fintrac::d::000", "t", "First part ends here."),
        Passage("fintrac::d::001", "t", "Second part starts here."),
    ]
    assert fintrac.resolve_anchor("ends here. second part", passages) == [
        "fintrac::d::000",
        "fintrac::d::001",
    ]
    assert fintrac.resolve_anchor("absent", passages) == []


def test_item_recall_ignores_case_punctuation_and_hashtags():
    items = ["LEGION", "high-risk exchange", "Hong Kong"]
    assert fintrac.item_recall("#ProjectLEGION; high risk exchanges", items) == 2 / 3
    assert fintrac.item_recall("anything", []) == 1.0
    assert fintrac.item_recall("", items) == 0.0


def _audit_file(tmp_path, rows):
    path = tmp_path / "audit.json"
    path.write_text(json.dumps({"version": "t", "questions": rows}))
    return path


def _row(qid, check, answers, anchor, items=None):
    row = {
        "id": qid,
        "split": "test",
        "category": "single-doc",
        "type": "lookup",
        "question": "?",
        "answers": answers,
        "documents": ["operation/demo"],
        "evidence": [{"document": "operation/demo", "anchor": anchor}],
        "answer_check": check,
    }
    if items:
        row["items"] = items
    return row


def test_audit_accepts_supported_answers(tmp_path):
    rows = [
        _row("s", "span", ["Example Credit Union"], "Project Pomme is led"),
        _row(
            "i", "items", ["#orchard and fraud"], "keyword", items=["orchard", "fraud"]
        ),
        _row(
            "t", "title", ["the demo alert"], "Phantom apples", items=["invented fraud"]
        ),
        _row("d", "derived", ["no"], "Phantom apples"),
    ]
    assert fintrac.audit_answers(_audit_file(tmp_path, rows), _snapshot()) == []


def test_audit_reports_unsupported_answers(tmp_path):
    rows = [
        _row("s", "span", ["Another Bank"], "Project Pomme is led"),
        _row("i", "items", ["x"], "keyword", items=["orchard", "plums"]),
        _row("t", "title", ["x"], "Phantom apples", items=["sanctions"]),
    ]
    problems = fintrac.audit_answers(_audit_file(tmp_path, rows), _snapshot())
    assert [p.split(":")[0] for p in problems] == ["s", "i", "t"]
    assert "'plums'" in problems[1]
