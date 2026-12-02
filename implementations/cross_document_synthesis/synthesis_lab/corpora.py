"""Corpus-neutral benchmark annotations; methods receive only passages and text."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from aieng.advanced_rag.corpora.musique import (
    MUSIQUE_CORPUS,
    MUSIQUE_QUESTIONS,
    MUSIQUE_REVISION,
    Passage,
    fetch_musique,
    load_musique,
)
from aieng.advanced_rag.corpora.natural_questions import (
    NQ_CORPUS,
    NQ_QUESTIONS,
    NQ_REVISION,
    fetch_nq,
    load_nq,
)


@dataclass(frozen=True)
class Question:
    """Evaluation annotation excluded from the Answerer constructor."""

    question_id: str
    question: str
    answers: tuple[str, ...]
    supporting_ids: tuple[str, ...]
    category: str
    original_id: str = ""
    wording: str = "original"


@dataclass(frozen=True)
class Corpus:
    """Verified corpus identity, passages and scorer-only annotations."""

    name: str
    passages: tuple[Passage, ...]
    questions: tuple[Question, ...]
    provenance: dict[str, Any]


def load_corpus(name: str, cache: Path, *, ruling: Path | None = None) -> Corpus:
    """Load the available corpora; MultiHop-RAG articles need a rights record."""
    if name == "musique":
        passages, questions = load_musique(fetch_musique(dest=cache / "corpus"))
        return Corpus(
            name,
            tuple(passages),
            tuple(
                Question(q.question_id, q.question, (q.answer, *q.answer_aliases), q.supporting_ids, f"{q.hops}-hop")
                for q in questions
            ),
            {
                "revision": MUSIQUE_REVISION,
                "questions_sha256": MUSIQUE_QUESTIONS.sha256,
                "corpus_sha256": MUSIQUE_CORPUS.sha256,
            },
        )
    if name == "nq":
        passages, nq = load_nq(fetch_nq(dest=cache / "corpus"))
        return Corpus(
            name,
            tuple(passages),
            tuple(Question(q.question_id, q.question, q.answers, q.supporting_ids, "single-hop") for q in nq),
            {
                "revision": NQ_REVISION,
                "questions_sha256": NQ_QUESTIONS.sha256,
                "corpus_sha256": NQ_CORPUS.sha256,
            },
        )
    if name == "multihop-rag" and ruling is not None:
        from aieng.advanced_rag.corpora.multihop_articles import load_articles, read_approval  # noqa: PLC0415
        from aieng.advanced_rag.corpora.multihop_rag import MULTIHOP_QUERIES  # noqa: PLC0415

        approval = read_approval(ruling)
        passages, records = load_articles(ruling=ruling, dest=cache / "corpus")
        return Corpus(
            name,
            tuple(passages),
            tuple(Question(q.question_id, q.question, (q.answer,), q.supporting_ids, q.category) for q in records),
            {
                "revision": approval.source.url,
                "questions_sha256": MULTIHOP_QUERIES.sha256,
                "corpus_sha256": approval.source.sha256,
                "article_ruling": approval.reference,
                "redistribution": approval.redistribution,
            },
        )
    if name in FINTRAC_SPLITS:
        return load_fintrac(name)
    raise ValueError(
        f"corpus unavailable: {name}; the article text is outside ODC-BY, so pass --article-ruling with a rights record"
    )


#: Corpus names for the FINTRAC question splits; "fintrac" selects both splits.
FINTRAC_SPLITS = {"fintrac": None, "fintrac-train": "train", "fintrac-test": "test"}
FINTRAC_DIR = Path(__file__).resolve().parents[1] / "fintrac"


def load_fintrac(name: str, *, snapshot: Path | None = None, allow_drift: bool = False) -> Corpus:
    """Load the cached FINTRAC snapshot and resolve the committed questions.

    The snapshot holds article text and stays in the local corpus cache; build it
    with ``build_fintrac_corpus.py``. Null questions are excluded here because
    supporting-passage recall is undefined for them; load them directly with
    ``fintrac.load_questions`` for abstention studies.
    """
    from aieng.advanced_rag.corpora import fintrac  # noqa: PLC0415

    path = snapshot or fintrac.snapshot_path()
    manifest_path = FINTRAC_DIR / "manifest.json"
    if not path.exists():
        raise ValueError(
            f"FINTRAC snapshot missing at {path}; run implementations/cross_document_synthesis/build_fintrac_corpus.py"
        )
    if not manifest_path.exists():
        raise ValueError("fintrac/manifest.json is missing; pin a snapshot with build_fintrac_corpus.py --pin")
    snap = fintrac.read_snapshot(path)
    manifest = json.loads(manifest_path.read_text())
    fintrac.check_against_manifest(snap, manifest, allow_drift=allow_drift)
    questions_path = FINTRAC_DIR / "questions.json"
    split = FINTRAC_SPLITS[name]
    records = fintrac.load_questions(questions_path, snap.passages, split=split, include_null=False)
    pinned = "".join(f"{d['slug']}:{d['text_sha256']};" for d in manifest["documents"])
    return Corpus(
        name,
        tuple(snap.passages),
        tuple(Question(q.question_id, q.question, q.answers, q.supporting_ids, q.category) for q in records),
        {
            "revision": f"{manifest['parser_version']}@{manifest['fetched_at']}",
            "questions_sha256": fintrac.questions_sha256(questions_path),
            "corpus_sha256": hashlib.sha256(pinned.encode()).hexdigest(),
            "split": split or "all",
            "licence": fintrac.FINTRAC_LICENCE.name,
        },
    )


def load_rewrites(path: Path, corpus: Corpus) -> Corpus:
    """Load a version and paired question_id/plain/obfuscated rewrite records."""
    payload = json.loads(path.read_bytes())
    if (
        set(payload) != {"version", "pairs"}
        or not isinstance(payload["version"], str)
        or not payload["version"].strip()
    ):
        raise ValueError("rewrites require a version and pairs")
    if corpus.name != "musique" or not isinstance(payload["pairs"], list) or not payload["pairs"]:
        raise ValueError("rewrites require nonempty MuSiQue pairs")
    known = {q.question_id: q for q in corpus.questions}
    seen: set[str] = set()
    records = []
    for pair in payload["pairs"]:
        if not isinstance(pair, dict) or set(pair) != {"question_id", "plain", "obfuscated"}:
            raise ValueError("each rewrite requires exactly question_id, plain, obfuscated")
        qid = pair["question_id"]
        if qid not in known or qid in seen:
            raise ValueError("unknown or duplicate rewrite ID")
        seen.add(qid)
        for wording in ("plain", "obfuscated"):
            text = pair[wording]
            if not isinstance(text, str) or not text.strip():
                raise ValueError("rewrite pair is incomplete")
            records.append(
                replace(
                    known[qid], question_id=f"{qid}::{wording}", question=text.strip(), original_id=qid, wording=wording
                )
            )
    return replace(
        corpus,
        questions=tuple(records),
        provenance=corpus.provenance
        | {
            "rewrite_version": payload["version"],
            "rewrite_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        },
    )
