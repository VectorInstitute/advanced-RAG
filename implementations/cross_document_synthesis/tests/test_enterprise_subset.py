"""The committed EnterpriseRAG subset loads into RI #2's corpus contract."""

from synthesis_lab.corpora import load_corpus
from synthesis_lab.enterprise import doc_id, doc_recall, load_enterprise_subset
from synthesis_lab.evaluation import question_scores


def test_subset_shape_and_labels() -> None:
    subset = load_enterprise_subset()
    corpus = subset.corpus
    ids = [p.passage_id for p in corpus.passages]
    assert len(ids) == len(set(ids))
    assert len(corpus.questions) == 20 and len(subset.unanswerable) == 4
    assert all(len(p.text) <= 1200 for p in corpus.passages)
    known = set(ids)
    for q in corpus.questions:
        assert q.supporting_ids and set(q.supporting_ids) <= known
        # Every gold document is represented among the supports.
        assert {doc_id(p) for p in q.supporting_ids} == set(subset.gold_docs[q.question_id])
    assert all(not q.supporting_ids for q in subset.unanswerable)


def test_registered_and_scorable() -> None:
    corpus = load_corpus("enterprise-rag-subset", cache=None)  # type: ignore[arg-type]
    q = corpus.questions[0]
    perfect = question_scores(q, {"retrieved_ids": list(q.supporting_ids), "abstained": True})
    assert perfect["all_supports_at_5"] == 1.0 or len(q.supporting_ids) > 5
    assert doc_recall((doc_id(q.supporting_ids[0]),), list(q.supporting_ids), 1) == 1.0
