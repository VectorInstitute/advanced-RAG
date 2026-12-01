"""Chunk the pooled pages and search them: BM25, dense, hybrid, reranked.

Built on the bootcamp library (``aieng.advanced_rag``) so the numbers are
comparable with the reference implementations:

* BM25 = ``retrieval.sparse.BM25Retriever`` (scopes on ``Chunk.doc_id``)
* dense = ``BAAI/bge-small-en-v1.5`` via ``SentenceTransformerEmbedder``, on CPU
* hybrid = ``retrieval.sparse.weighted_rrf``
* rerank = ``retrieval.rerankers.CrossEncoderReranker``
* scoring = ``evaluation.score_retrieval``

Scope trick: ``Chunk.doc_id`` holds the *search scope* (the company ticker, or
"ALL"), and the page id lives in the chunk id (``"<page_id>::007"``). The
library's BM25 then filters by company for free, and judging stays per page.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from aieng.advanced_rag.retrieval.corpus import Chunk, Query
from aieng.advanced_rag.retrieval.sparse import BM25Retriever, weighted_rrf

from .data import Page


CACHE = Path("~/.cache/convfinqa-twin").expanduser()
CHUNK_CHARS = 800


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
def _windows(lines: Sequence[str], limit: int) -> list[str]:
    """Pack lines into windows of at most ``limit`` characters (a line never splits)."""
    out, cur = [], ""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if cur and len(cur) + 1 + len(line) > limit:
            out.append(cur)
            cur = line
        else:
            cur = f"{cur} {line}".strip()
    if cur:
        out.append(cur)
    return out


def chunk_pages(pages: dict[str, Page], variant: str = "plain", scope: str = "company") -> list[Chunk]:
    """Split every page into chunks.

    variant
        ``plain``: text windows + the table as raw ``a | b | c`` rows.
        ``table_aware``: every chunk starts with "[COMPANY YEAR annual report, page N]",
        and table rows are written as "row label | column: value ; ...".
    scope
        ``company``: search only the asking company's pages. ``global``: all 1,806 pages.
    """
    if variant not in {"plain", "table_aware"}:
        raise ValueError(variant)
    chunks: list[Chunk] = []
    for page in pages.values():
        key = page.company if scope == "company" else "ALL"
        if variant == "plain":
            table_lines = [" | ".join(r) for r in page.table]
            prefix = ""
        else:
            table_lines = page.table_rows_as_facts()
            prefix = page.header + " "
        pieces = (
            _windows(page.pre_text, CHUNK_CHARS)
            + _windows(table_lines, CHUNK_CHARS)
            + _windows(page.post_text, CHUNK_CHARS)
        )
        for i, text in enumerate(pieces):
            chunks.append(Chunk(f"{page.page_id}::{i:03d}", key, prefix + text, 0, len(text)))
    return chunks


def page_of(chunk_id: str) -> str:
    return chunk_id.split("::", 1)[0]


# --------------------------------------------------------------------------- #
# Searcher
# --------------------------------------------------------------------------- #
@dataclass
class SearchConfig:
    method: str = "bm25"  # bm25 | dense | hybrid
    dense_weight: float = 0.5  # hybrid only
    rerank: bool = False  # cross-encoder over the top RERANK_DEPTH chunks
    chunk_depth: int = 50  # chunks pulled before collapsing to pages


class Searcher:
    """Index chunks once; return ranked *page ids* for a question within a scope."""

    def __init__(self, chunks: list[Chunk], need_dense: bool = True, need_rerank: bool = False):
        self.chunks = chunks
        self.by_id = {c.chunk_id: c for c in chunks}
        self.bm25 = BM25Retriever()
        self.bm25.index(chunks)
        self._scope_rows: dict[str, np.ndarray] = {}
        for i, c in enumerate(chunks):
            self._scope_rows.setdefault(c.doc_id, []).append(i)  # type: ignore[arg-type]
        self._scope_rows = {k: np.array(v) for k, v in self._scope_rows.items()}
        self.embedder = None
        self.matrix: np.ndarray | None = None
        if need_dense:
            self._build_dense()
        self.reranker = None
        if need_rerank:
            from aieng.advanced_rag.retrieval.rerankers import CrossEncoderReranker

            self.reranker = CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")

    def _build_dense(self) -> None:
        from aieng.advanced_rag.retrieval.embedders import SentenceTransformerEmbedder

        self.embedder = SentenceTransformerEmbedder("BAAI/bge-small-en-v1.5")
        texts = [c.indexed_text for c in self.chunks]
        digest = hashlib.sha256("\x1f".join(texts).encode()).hexdigest()[:16]
        path = CACHE / f"emb_{digest}.npy"
        if path.exists():
            self.matrix = np.load(path)
        else:
            print(f"embedding {len(texts)} chunks on CPU (cached after the first run) ...")
            m = np.asarray(self.embedder.encode(texts), dtype=np.float32)
            m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-12
            CACHE.mkdir(parents=True, exist_ok=True)
            np.save(path, m)
            self.matrix = m

    def _dense(self, question: str, scope: str, k: int) -> list[str]:
        assert self.embedder is not None and self.matrix is not None
        rows = self._scope_rows.get(scope)
        if rows is None:
            return []
        q = np.asarray(self.embedder.encode_queries([question])[0], dtype=np.float32)
        q /= np.linalg.norm(q) + 1e-12
        scores = self.matrix[rows] @ q
        order = np.argsort(-scores)[:k]
        return [self.chunks[rows[j]].chunk_id for j in order]

    def _bm25(self, question: str, scope: str, k: int) -> list[str]:
        hits = self.bm25.search(Query("q", scope, "", question), k=k)
        return [h.chunk_id for h in hits]

    def chunk_ranking(self, question: str, scope: str, cfg: SearchConfig) -> list[str]:
        k = cfg.chunk_depth
        if cfg.method == "bm25":
            ranked = self._bm25(question, scope, k)
        elif cfg.method == "dense":
            ranked = self._dense(question, scope, k)
        elif cfg.method == "hybrid":
            fused = weighted_rrf(
                [self._bm25(question, scope, k), self._dense(question, scope, k)],
                [1 - cfg.dense_weight, cfg.dense_weight],
                limit=k,
            )
            ranked = [cid for cid, _ in fused]
        else:
            raise ValueError(cfg.method)
        if cfg.rerank and self.reranker is not None:
            depth = min(30, len(ranked))
            head = [(cid, self.by_id[cid].indexed_text) for cid in ranked[:depth]]
            ranked = self.reranker.rerank(question, head, k=depth) + ranked[depth:]
        return ranked

    def page_ranking(self, question: str, scope: str, cfg: SearchConfig, pages: int = 5) -> list[str]:
        """Collapse the chunk ranking to distinct pages, best first."""
        out: list[str] = []
        for cid in self.chunk_ranking(question, scope, cfg):
            p = page_of(cid)
            if p not in out:
                out.append(p)
                if len(out) == pages:
                    break
        return out
