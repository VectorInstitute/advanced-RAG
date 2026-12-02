"""Helpers shared by the Air Canada notebooks (00_prepare_data, 01_harness_and_baseline).

``00_prepare_data`` writes two files under ``data/prepared/``:

* ``corpus.jsonl``: one row per page, ``{url, title, language, text, source}``.
* ``queries.jsonl``: one row per question, ``{query_id, set, language, question,
  expected_urls, facts}``, where ``set`` is ``non_negotiable`` or ``silver``.

``01_harness_and_baseline`` loads them and scores retrievers against the shared
harness in ``aieng.advanced_rag``.

Relevance is judged at **page level**, because both labelled sets name the page
a customer should land on (``expected_links`` / ``expected_urls``), not a span. A
retrieved chunk counts through its page: ranked chunks are collapsed to ranked
unique URLs, so a page that fills the top ten with its own chunks cannot score
more than one hit. Silver questions also carry a verbatim supporting quote, so
they additionally get **fact-level** judgments: the chunks that contain the quote.

Retrieval is corpus-wide. The shared retrievers scope a query to one document, so
every chunk is indexed under ``CORPUS_SCOPE`` and every query is scoped to it.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlparse, urlunparse

from aieng.advanced_rag.corpora.chunking import chunk_document
from aieng.advanced_rag.retrieval.corpus import Chunk, Query


HERE = Path(__file__).resolve().parent
PREPARED = HERE / "data" / "prepared"

#: Every chunk is indexed under this doc id, and every query is scoped to it,
#: so a query ranks the whole corpus. Same convention as the synthetic-set code.
CORPUS_SCOPE = "*"


def normalise_url(url: str) -> str:
    """One spelling per page: https, no fragment or query, no trailing slash.

    Expected links in the labelled data carry fragments (``...children.html#/``)
    and the odd ``http://`` or trailing slash; the crawl stores clean URLs.
    """
    parts = urlparse((url or "").strip())
    if not parts.netloc:
        return (url or "").strip()
    path = parts.path.rstrip("/")
    return urlunparse(("https", parts.netloc.lower(), path, "", "", ""))


def load_jsonl(path: Path | str) -> list[dict]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path: Path | str, rows: Iterable[dict]) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with Path(path).open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def load_prepared(prepared: Path = PREPARED) -> tuple[list[dict], list[dict]]:
    """``(pages, questions)`` as written by ``00_prepare_data``."""
    corpus, queries = prepared / "corpus.jsonl", prepared / "queries.jsonl"
    if not corpus.exists() or not queries.exists():
        raise FileNotFoundError(f"{prepared} is empty; run 00_prepare_data.ipynb first")
    return load_jsonl(corpus), load_jsonl(queries)


# --- chunks, queries, judgments -------------------------------------------------

def url_of(chunk_id: str) -> str:
    """The page a chunk came from. Chunk ids are ``"{url}::{index:04d}"``."""
    return chunk_id.rsplit("::", 1)[0]


def build_chunks(pages: Sequence[dict], *, chunk_chars: int = 1200, overlap_chars: int = 200) -> list[Chunk]:
    """Fixed-width character chunks, all indexed under :data:`CORPUS_SCOPE`.

    The page title is not prepended; chunking variants that add context are a
    later experiment, and the baseline should not have them.
    """
    chunks: list[Chunk] = []
    for page in pages:
        for chunk in chunk_document(page["url"], page["text"], chunk_chars=chunk_chars, overlap_chars=overlap_chars):
            chunks.append(replace(chunk, doc_id=CORPUS_SCOPE))
    return chunks


def build_queries(rows: Sequence[dict]) -> list[Query]:
    """Corpus-scoped queries. ``Query.answers`` stays empty: relevance is by page."""
    return [
        Query(query_id=r["query_id"], doc_id=CORPUS_SCOPE, category=r.get("category", "") or r["set"],
              question=r["question"])
        for r in rows
    ]


def page_qrels(rows: Sequence[dict], corpus_urls: set[str]) -> dict[str, set[str]]:
    """Query id to the expected pages that exist in the corpus. Empty means unanswerable here."""
    return {r["query_id"]: {u for u in map(normalise_url, r["expected_urls"]) if u in corpus_urls} for r in rows}


def page_runs(chunk_runs: dict[str, list[str]], k: int) -> dict[str, list[str]]:
    """Collapse ranked chunk ids to ranked unique URLs, keeping first appearance, cut at ``k``."""
    out: dict[str, list[str]] = {}
    for qid, ranking in chunk_runs.items():
        seen: list[str] = []
        for chunk_id in ranking:
            url = url_of(chunk_id)
            if url not in seen:
                seen.append(url)
        out[qid] = seen[:k]
    return out


def _fold(text: str) -> str:
    """Case, accent, quote and whitespace folding for quote matching."""
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).strip().lower()


def fact_qrels(rows: Sequence[dict], chunks: Sequence[Chunk]) -> dict[str, set[str]]:
    """Query id to the chunks that contain one of its supporting quotes, verbatim.

    A quote that straddles a chunk boundary and is longer than the overlap is in
    no single chunk; that question gets an empty set and drops out of the scores,
    and :func:`fact_coverage` counts how many did.
    """
    folded = [(c.chunk_id, _fold(c.text)) for c in chunks]
    out: dict[str, set[str]] = {}
    for row in rows:
        quotes = [_fold(f.get("support_quote", "")) for f in row.get("facts") or []]
        quotes = [q for q in quotes if len(q) >= 20]
        out[row["query_id"]] = {
            chunk_id for chunk_id, text in folded if any(q in text for q in quotes)
        }
    return out


def fact_coverage(qrels: dict[str, set[str]]) -> tuple[int, int]:
    """``(questions with a judged chunk, questions)``."""
    return sum(1 for v in qrels.values() if v), len(qrels)


def hit_at(runs: dict[str, list[str]], qrels: dict[str, set[str]], ks: Sequence[int] = (1, 3, 5, 10)) -> dict[int, float]:
    """Share of judged questions with a relevant item in the top ``k`` of ``runs``."""
    judged = [q for q in runs if qrels.get(q)]
    return {k: round(sum(1 for q in judged if qrels[q] & set(runs[q][:k])) / len(judged), 4) for k in ks}
