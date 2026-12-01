#!/usr/bin/env python3
"""Compare plain and table-aware chunking question by question on FinanceBench.

``score_table_retrieval.py`` reports one retrieval failure rate per chunking.
This script keeps each question's outcome, so the two chunkings are compared on
the same questions: an exact McNemar test on the questions where only one
chunking finds a gold page in the top 10, and a paired bootstrap 95% interval on
the difference in failure rate and in mean reciprocal rank (MRR).

The table-aware chunking makes more, smaller chunks, so ten of its chunks hold
less text than ten plain windows. The report also compares the two at an equal
budget of retrieved characters, 12,000 by default, which is ten plain chunks.

Each chunking runs as its own step and is cached through the artifact cache, so
the two can run in parallel and a repeat run reads the cache. The dense arm's
top chunks for each question are written to the local cache for
``answer_numeric.py``. They hold filing text, licensed CC BY-NC 4.0, so they
stay in the cache and are never committed.

Examples
--------
Retrieve with each chunking, then write the paired report::

    $ python paired_retrieval.py run --strategy plain table_aware
    $ python paired_retrieval.py report --out outputs/paired_retrieval.json

Pass ``--device cuda`` to both to embed on a GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from aieng.advanced_rag.cache import CacheKey, TieredResultCache
from aieng.advanced_rag.cache.paths import root as cache_root
from aieng.advanced_rag.corpora.financebench import FINANCEBENCH_COMMIT, load_queries
from aieng.advanced_rag.evaluation.multihop import mcnemar_exact, paired_bootstrap
from aieng.advanced_rag.ingestion import PARSER_VERSION
from aieng.advanced_rag.retrieval.embedders import SentenceTransformerEmbedder
from aieng.advanced_rag.retrieval.filings import Strategy, build_filing_slice, chunk_filing, load_document
from aieng.advanced_rag.retrieval.retrievers import DenseRetriever, Ranker
from aieng.advanced_rag.retrieval.sparse import BM25Retriever


RI_ID = "ri3"
EMBEDDER = "BAAI/bge-small-en-v1.5"
STRATEGIES: tuple[Strategy, ...] = ("plain", "table_aware")
ARMS = ("bm25", "dense")
#: How deep each arm ranks, so the character-budget view can reach past rank 10.
DEPTH = 50
#: How many dense chunks per question are kept for the reader.
CONTEXT_K = 10


def default_root() -> Path:
    """Return where the ingestion script wrote the section folders."""
    return Path(cache_root()) / "ingestion" / "financebench"


def ranking_digest(value: Mapping[str, Any]) -> str:
    """Return a SHA-256 of one chunking's dense rankings, which names its contexts."""
    ranked = {qid: row["dense"]["ranked"] for qid, row in sorted(value["per_query"].items())}
    return hashlib.sha256(json.dumps(ranked, sort_keys=True).encode()).hexdigest()


def contexts_path(strategy: str, digest: str, max_chars: int) -> Path:
    """Return the local file holding the chunk texts for one dense ranking."""
    return Path(cache_root()) / RI_ID / "contexts" / f"{strategy}-dense-c{max_chars}-{digest[:16]}.json"


def write_contexts(strategy: Strategy, value: Mapping[str, Any], root: Path, max_chars: int) -> Path:
    """Write each question's dense ranking to depth 50, with chunk text, for the reader.

    The file holds filing text, licensed CC BY-NC 4.0, so it stays in the local
    cache. Its name and its ``ranking_sha256`` field tie it to one ranking, so
    the reader cannot pair a stale context with a fresh ranking.
    """
    digest = ranking_digest(value)
    path = contexts_path(strategy, digest, max_chars)
    if path.is_file():
        return path
    texts: dict[str, str] = {}
    doc_ids = {c.rsplit("::", 1)[0] for row in value["per_query"].values() for c in row["dense"]["ranked"]}
    for doc_id in sorted(doc_ids):
        filing = chunk_filing(doc_id, load_document(root / doc_id), strategy=strategy, max_chars=max_chars)
        texts.update({chunk.chunk_id: chunk.text for chunk in filing.chunks})
    queries = {
        qid: [
            {"chunk_id": c, "text": texts[c], "relevant": i + 1 in row["dense"]["relevant_ranks"]}
            for i, c in enumerate(row["dense"]["ranked"])
        ]
        for qid, row in value["per_query"].items()
    }
    payload = {
        "ranking_sha256": digest,
        "strategy": strategy,
        "max_chars": max_chars,
        "depth": DEPTH,
        "queries": queries,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def run_key(strategy: Strategy, folders: Mapping[str, Path], max_chars: int, device: str = "cpu") -> CacheKey:
    """Return the cache key for one chunking's per-question rankings."""
    return CacheKey(
        ri_id=RI_ID,
        artifact_type="table-retrieval-runs",
        producer_id="paired_retrieval",
        config={
            "dataset_commit": FINANCEBENCH_COMMIT,
            "parser_version": PARSER_VERSION,
            "strategy": strategy,
            "max_chars": max_chars,
            "depth": DEPTH,
            "embedder": EMBEDDER,
            "device": device,
            "filings": sorted(folders),
        },
    )


def rank_strategy(
    strategy: Strategy, folders: Mapping[str, Path], max_chars: int, device: str = "cpu"
) -> dict[str, Any]:
    """Chunk every filing one way, rank with both arms, and keep each ranking.

    The value holds chunk identifiers, chunk lengths, and ranks, and no text.
    :func:`write_contexts` adds the chunk texts the reader needs.
    """
    began = time.perf_counter()
    sliced = build_filing_slice(load_queries(), dict(folders), strategy=strategy, max_chars=max_chars)
    by_id = {chunk.chunk_id: chunk for chunk in sliced.chunks}
    arms: dict[str, Ranker] = {
        "bm25": BM25Retriever(),
        "dense": DenseRetriever(SentenceTransformerEmbedder(EMBEDDER, device=device)),
    }
    per_query: dict[str, dict[str, Any]] = {q.query_id: {} for q in sliced.queries}
    for name, retriever in arms.items():
        retriever.index(sliced.chunks)
        for query in sliced.queries:
            ranked = [hit.chunk_id for hit in retriever.search(query.as_query(), k=DEPTH)]
            relevant = sliced.qrels[query.query_id]
            per_query[query.query_id][name] = {
                "ranked": ranked,
                "lengths": [len(by_id[c].text) for c in ranked],
                "relevant_ranks": [i + 1 for i, c in enumerate(ranked) if c in relevant],
                "relevant_count": len(relevant),
            }
    return {
        "strategy": strategy,
        "chunks": len(sliced.chunks),
        "uncovered": sliced.uncovered,
        "per_query": per_query,
        "seconds": round(time.perf_counter() - began, 1),
    }


def load_strategy(
    strategy: Strategy,
    root: Path,
    max_chars: int,
    *,
    compute: bool,
    force_refresh: bool = False,
    device: str = "cpu",
) -> dict[str, Any]:
    """Return one chunking's rankings from the cache, computing them when allowed."""
    folders = {path.parent.name: path.parent for path in sorted(root.glob("*/ingestion.json"))}
    key = run_key(strategy, folders, max_chars, device)
    cache = TieredResultCache()
    if not compute:
        hit = cache.get(key)
        if hit is None:
            raise SystemExit(f"no cached rankings for {strategy}: run `paired_retrieval.py run --strategy {strategy}`")
        return dict(hit.value)
    result = cache.load_or_compute(
        key, lambda: rank_strategy(strategy, folders, max_chars, device), force_refresh=force_refresh
    )
    return dict(result.value)


def outcome(record: Mapping[str, Any], k: int, budget: int) -> dict[str, Any]:
    """Score one question's ranking at ``k`` and at a character budget."""
    ranks: list[int] = list(record["relevant_ranks"])
    first = ranks[0] if ranks else None
    hit_k = first is not None and first <= k
    # Whole chunks only: the first chunk that would pass the budget ends the list.
    spent, within = 0, 0
    for length in record["lengths"]:
        if spent + length > budget:
            break
        spent += length
        within += 1
    return {
        "first_relevant_rank": first,
        "hit_at_k": hit_k,
        "reciprocal_rank_at_k": round(1.0 / first, 6) if hit_k and first else 0.0,
        "chunks_in_budget": within,
        "chars_in_budget": spent,
        "hit_in_budget": first is not None and first <= within,
    }


def interval(a: Sequence[float], b: Sequence[float]) -> dict[str, float | bool]:
    """Return the paired bootstrap of ``mean(a - b)`` as a plain dictionary."""
    boot = paired_bootstrap(a, b, samples=10_000, seed=0)
    return {
        "difference": round(boot.mean_difference, 4),
        "low": round(boot.low, 4),
        "high": round(boot.high, 4),
        "excludes_zero": boot.excludes_zero,
    }


def compare(plain: Sequence[bool], aware: Sequence[bool]) -> dict[str, Any]:
    """Compare two hit vectors: rates, McNemar, and a paired 95% interval.

    Differences are table-aware minus plain, in retrieval failure, so a positive
    difference means table-aware fails more often.
    """
    test = mcnemar_exact(plain, aware)
    n = len(plain)
    return {
        "plain_failure": round(1 - sum(plain) / n, 4),
        "table_aware_failure": round(1 - sum(aware) / n, 4),
        "only_plain_hits": test.only_a,
        "only_table_aware_hits": test.only_b,
        "mcnemar_p": round(test.p_value, 4),
        "failure_difference": interval([float(not x) for x in aware], [float(not x) for x in plain]),
    }


def paired_report(
    runs: Mapping[str, Mapping[str, Any]],
    categories: Mapping[str, str],
    *,
    k: int = 10,
    budget: int = 12_000,
    max_chars: int = 1200,
) -> dict[str, Any]:
    """Build the paired comparison from both chunkings' rankings.

    Parameters
    ----------
    runs : mapping
        Strategy name to the value :func:`rank_strategy` returned.
    categories : mapping
        Query identifier to its FinanceBench question type.
    k : int, optional
        Rank cut-off for failure and MRR.
    budget : int, optional
        Characters of retrieved text for the equal-budget view.
    max_chars : int, optional
        The chunk size both chunkings were cut at, recorded in the report.

    Returns
    -------
    dict
        Per-arm comparisons and per-query outcomes, holding identifiers and
        numbers only.
    """
    if set(runs["plain"]["per_query"]) != set(runs["table_aware"]["per_query"]):
        raise ValueError("the two chunkings ranked different questions, so they cannot be paired")
    ids = sorted(runs["plain"]["per_query"])
    per_query: dict[str, dict[str, Any]] = {}
    for qid in ids:
        per_query[qid] = {"category": categories.get(qid, "")}
        for strategy in STRATEGIES:
            for arm in ARMS:
                per_query[qid][f"{strategy}/{arm}"] = outcome(runs[strategy]["per_query"][qid][arm], k, budget)
    arms: dict[str, Any] = {}
    for arm in ARMS:
        rows = [(per_query[q][f"plain/{arm}"], per_query[q][f"table_aware/{arm}"]) for q in ids]
        at_k = compare([p["hit_at_k"] for p, _ in rows], [t["hit_at_k"] for _, t in rows])
        at_k["plain_mrr"] = round(sum(p["reciprocal_rank_at_k"] for p, _ in rows) / len(rows), 4)
        at_k["table_aware_mrr"] = round(sum(t["reciprocal_rank_at_k"] for _, t in rows) / len(rows), 4)
        at_k["mrr_difference"] = interval(
            [t["reciprocal_rank_at_k"] for _, t in rows], [p["reciprocal_rank_at_k"] for p, _ in rows]
        )
        budgeted = compare([p["hit_in_budget"] for p, _ in rows], [t["hit_in_budget"] for _, t in rows])
        budgeted["plain_mean_chunks"] = round(sum(p["chunks_in_budget"] for p, _ in rows) / len(rows), 2)
        budgeted["table_aware_mean_chunks"] = round(sum(t["chunks_in_budget"] for _, t in rows) / len(rows), 2)
        budgeted["plain_mean_chars"] = round(sum(p["chars_in_budget"] for p, _ in rows) / len(rows))
        budgeted["table_aware_mean_chars"] = round(sum(t["chars_in_budget"] for _, t in rows) / len(rows))
        by_category: dict[str, Any] = {}
        for category in sorted({per_query[q]["category"] for q in ids}):
            subset = [r for q, r in zip(ids, rows, strict=True) if per_query[q]["category"] == category]
            by_category[category] = compare([p["hit_at_k"] for p, _ in subset], [t["hit_at_k"] for _, t in subset])
            by_category[category]["queries"] = len(subset)
        arms[arm] = {"at_k": at_k, "equal_budget": budgeted, "by_category": by_category}
    return {
        "paired": True,
        "k": k,
        "budget_chars": budget,
        "queries": len(ids),
        "chunks": {s: runs[s]["chunks"] for s in STRATEGIES},
        "max_chars": max_chars,
        "rankings": {s: ranking_digest(runs[s]) for s in STRATEGIES},
        "bootstrap": {"samples": 10_000, "seed": 0, "confidence": 0.95},
        "arms": arms,
        "per_query": per_query,
    }


def print_report(report: Mapping[str, Any]) -> None:
    """Print the paired comparison as a short table."""
    print(f"{report['queries']} queries, k={report['k']}, budget {report['budget_chars']:,} characters")
    for arm, row in report["arms"].items():
        for view in ("at_k", "equal_budget"):
            r = row[view]
            ci = r["failure_difference"]
            print(
                f"{arm:5} {view:12} failure plain {r['plain_failure']:.4f} table-aware {r['table_aware_failure']:.4f}  "
                f"only plain {r['only_plain_hits']:2} only table-aware {r['only_table_aware_hits']:2}  "
                f"McNemar p {r['mcnemar_p']:.3f}  difference {ci['difference']:+.4f} [{ci['low']:+.4f}, {ci['high']:+.4f}]"
            )


def main(argv: Sequence[str] | None = None) -> int:
    """Run one chunking's rankings, or write the paired report from both."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="rank every question with one chunking")
    run.add_argument("--strategy", choices=STRATEGIES, nargs="+", required=True)
    run.add_argument("--force-refresh", action="store_true")
    report = sub.add_parser("report", help="compare the two cached chunkings")
    report.add_argument("--k", type=int, default=10)
    report.add_argument("--budget", type=int, default=12_000)
    report.add_argument("--out", type=Path, default=None)
    for p in (run, report):
        p.add_argument("--root", type=Path, default=None)
        p.add_argument("--max-chars", type=int, default=1200)
        p.add_argument("--device", default="cpu", help="torch device for the dense arm, such as cuda")
    args = parser.parse_args(argv)
    root = args.root or default_root()

    if args.command == "run":
        for strategy in args.strategy:
            value = load_strategy(
                strategy, root, args.max_chars, compute=True, force_refresh=args.force_refresh, device=args.device
            )
            path = write_contexts(strategy, value, root, args.max_chars)
            print(f"{strategy}: {value['chunks']} chunks, {len(value['per_query'])} queries, {value['seconds']} s")
            print(f"  reader contexts: {path}")
        return 0

    runs = {s: load_strategy(s, root, args.max_chars, compute=False, device=args.device) for s in STRATEGIES}
    categories = {q.query_id: q.category for q in load_queries()}
    result = {
        "produced_by": {
            "model": None,
            "model_calls": 0,
            "embeddings": EMBEDDER,
            "device": args.device,
            "producer": "paired_retrieval.py report",
            "note": "BM25 and local dense retrieval; no chat model is called.",
        },
        **paired_report(runs, categories, k=args.k, budget=args.budget, max_chars=args.max_chars),
    }
    print_report(result)
    if args.out is not None:
        args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
