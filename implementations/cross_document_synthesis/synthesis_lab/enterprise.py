"""EnterpriseRAG-Bench 100-document subset in RI #2's Corpus contract.

The subset (``data/enterprise_rag_bench_subset``) ships whole documents with
document-level gold labels. RI #2 methods rank passages and spend a fixed
five-passage budget, so documents are cut into overlapping character windows
that fit the pinned bge-small encoder (512 tokens), and passage IDs keep the
source document: ``erb::<doc_id>::<chunk>``.

Gold labels become passage labels. Each answer fact selects the gold-document
chunk that covers most of its content words, and every gold document keeps at
least its best chunk, so ``recall_at_k`` asks "did the answer-bearing windows
surface?" rather than "did every window of a long ticket surface?". Use
``doc_recall`` for the document-level view the subset README reports.

``info_not_found`` questions have no gold documents; RI #2's scorer divides by
the support count, so they are returned separately for an abstention check.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from aieng.advanced_rag.corpora.chunking import chunk_document
from aieng.advanced_rag.corpora.musique import Passage

from .corpora import Corpus, Question


NAME = "enterprise-rag-subset"
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ROOT = REPOSITORY_ROOT / "data/enterprise_rag_bench_subset"
CHUNK_CHARS = 1200
OVERLAP_CHARS = 200
PREFIX = "erb::"
_STOP = frozenset(
    [
        "the",
        "and",
        "for",
        "that",
        "with",
        "this",
        "from",
        "was",
        "were",
        "are",
        "has",
        "have",
        "had",
        "not",
        "but",
        "its",
        "into",
        "when",
        "which",
        "what",
        "who",
        "how",
        "why",
        "their",
        "they",
        "them",
        "than",
        "then",
        "there",
        "these",
        "those",
        "been",
        "being",
        "also",
        "any",
        "all",
        "can",
        "could",
        "should",
        "would",
        "will",
        "via",
        "per",
    ]
)


@dataclass(frozen=True)
class EnterpriseSubset:
    """Scorable corpus, abstention-only questions, and inspectable support labels."""

    corpus: Corpus
    unanswerable: tuple[Question, ...]
    gold_docs: dict[str, tuple[str, ...]]
    labels: dict[str, dict[str, Any]]


def _read(path: Path) -> tuple[dict[str, Any], str]:
    _, front, body = path.read_text(encoding="utf-8").split("---\n", 2)
    return yaml.safe_load(front), body.strip()


def _section(body: str, heading: str) -> str:
    match = re.search(rf"^## {re.escape(heading)}\n\n(.*?)(?=\n## |\Z)", body, re.S | re.M)
    if not match:
        raise ValueError(f"missing section: {heading}")
    return match.group(1).strip()


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9][a-z0-9._-]*[a-z0-9]|[a-z0-9]", text.lower()) if len(w) > 2} - _STOP


def doc_id(passage_id: str) -> str:
    """Return the source document of an ``erb::`` passage ID."""
    if not passage_id.startswith(PREFIX):
        raise ValueError(f"not an EnterpriseRAG passage ID: {passage_id}")
    return passage_id[len(PREFIX) :].rsplit("::", 1)[0]


def doc_recall(gold_docs: tuple[str, ...], ranked_ids: list[str], k: int) -> float:
    """Fraction of gold documents with any chunk in the top ``k`` passages."""
    found = {doc_id(p) for p in ranked_ids[:k]}
    return len(set(gold_docs) & found) / len(gold_docs)


def _digest(paths: list[Path], extra: str) -> str:
    h = hashlib.sha256(extra.encode())
    for path in paths:
        h.update(path.name.encode() + b"\0" + path.read_bytes())
    return h.hexdigest()


def load_enterprise_subset(
    root: Path = DEFAULT_ROOT, *, chunk_chars: int = CHUNK_CHARS, overlap_chars: int = OVERLAP_CHARS
) -> EnterpriseSubset:
    """Parse the Markdown subset into chunk passages and scorer-only questions."""
    doc_paths = sorted((root / "documents").glob("*.md"))
    question_paths = sorted((root / "questions").glob("*.md"))
    if not doc_paths or not question_paths:
        raise FileNotFoundError(f"no subset documents/questions under {root}")

    passages: list[Passage] = []
    by_doc: dict[str, list[Passage]] = {}
    for path in doc_paths:
        meta, body = _read(path)
        title = str(meta["title"])
        # The body repeats the title as a heading; passage_text already prefixes it.
        text = re.sub(rf"^# {re.escape(title)}\s*\n", "", body, count=1).strip() or body
        chunks = chunk_document(meta["doc_id"], text, chunk_chars=chunk_chars, overlap_chars=overlap_chars)
        doc_passages = [Passage(PREFIX + c.chunk_id, title, c.text) for c in chunks]
        by_doc[meta["doc_id"]] = doc_passages
        passages.extend(doc_passages)

    questions: list[Question] = []
    unanswerable: list[Question] = []
    gold_docs: dict[str, tuple[str, ...]] = {}
    labels: dict[str, dict[str, Any]] = {}
    for path in question_paths:
        meta, body = _read(path)
        qid, category = str(meta["question_id"]), str(meta["question_type"])
        text, answer = _section(body, "Question"), _section(body, "Gold answer")
        facts = [line[2:].strip() for line in _section(body, "Answer facts").splitlines() if line.startswith("- ")]
        # The source occasionally lists a gold document twice.
        expected = tuple(dict.fromkeys(meta["expected_doc_ids"] or ()))
        missing = [d for d in expected if d not in by_doc]
        if missing:
            raise ValueError(f"{qid}: gold documents absent from the subset: {missing}")
        if not expected:
            unanswerable.append(Question(f"erb::{qid}", text, (answer,), (), category, original_id=qid))
            continue
        candidates = [p for d in expected for p in by_doc[d]]
        chosen: dict[str, float] = {}
        for fact in facts or [answer]:
            want = _words(fact)
            if not want:
                continue
            best = max(candidates, key=lambda p: len(want & _words(p.text)))
            chosen[best.passage_id] = max(chosen.get(best.passage_id, 0.0), len(want & _words(best.text)) / len(want))
        for d in expected:
            if not any(doc_id(pid) == d for pid in chosen):
                want = _words(answer + " " + text)
                best = max(by_doc[d], key=lambda p: len(want & _words(p.text)))
                chosen[best.passage_id] = len(want & _words(best.text)) / max(len(want), 1)
        order = {p.passage_id: i for i, p in enumerate(passages)}
        supports = tuple(sorted(chosen, key=order.__getitem__))
        questions.append(Question(f"erb::{qid}", text, (answer,), supports, category, original_id=qid))
        gold_docs[f"erb::{qid}"] = expected
        labels[f"erb::{qid}"] = {
            "gold_docs": list(expected),
            "gold_doc_chunks": sum(len(by_doc[d]) for d in expected),
            "supports": {pid: round(score, 3) for pid, score in sorted(chosen.items(), key=lambda kv: order[kv[0]])},
            "fact_count": len(facts),
        }

    config = f"chunk_chars={chunk_chars};overlap_chars={overlap_chars};labels=fact-overlap-v1"
    corpus = Corpus(
        NAME,
        tuple(passages),
        tuple(questions),
        {
            "revision": "enterprise-rag-bench-subset seed42 (" + config + ")",
            "source": "https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench",
            "licence": "MIT",
            "corpus_sha256": _digest(doc_paths, config),
            "questions_sha256": _digest(question_paths, config),
            "documents": len(doc_paths),
            "chunking": {"chunk_chars": chunk_chars, "overlap_chars": overlap_chars},
        },
    )
    return EnterpriseSubset(corpus, tuple(unanswerable), gold_docs, labels)


def enterprise_inputs(cache: Path | None = None) -> tuple[EnterpriseSubset, Any, Any]:
    """Return ``(subset, vectors, encode)``, a drop-in for ``synthetic_corpus()``.

    ``subset.corpus`` has ``passages`` and ``questions`` like the synthetic corpus.
    Vectors come from the cache that ``prepare_enterprise_subset.py`` fills.
    """
    from .runtime import DEFAULT_CACHE  # noqa: PLC0415 - loads the embedder stack
    from .vectors import corpus_vectors  # noqa: PLC0415

    subset = load_enterprise_subset()
    vectors, encode, _ = corpus_vectors(subset.corpus, cache or DEFAULT_CACHE.parent / "ri2-complete")
    return subset, vectors, encode
