"""Step 2: score retrieval only (no LLM, no cost). Finds the gold page for every turn.

Examples (from ~/advanced-RAG):
    python implementations/convfinqa_twin/run_retrieval.py                      # BM25, raw question
    python implementations/convfinqa_twin/run_retrieval.py --query history      # glue earlier turns on
    python implementations/convfinqa_twin/run_retrieval.py --all                # the full comparison grid
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from aieng.advanced_rag.evaluation import score_retrieval  # noqa: E402

from twin.data import load  # noqa: E402
from twin.retrieval import SearchConfig, Searcher, chunk_pages  # noqa: E402
from twin.tracing import Tracer  # noqa: E402


OUT = Path(__file__).parent / "outputs"


def turn_queries(conversations, mode: str):
    """Yield (query_id, company, gold_page, query_text) for every turn."""
    for conv in conversations:
        history: list[str] = []
        for t, turn in enumerate(conv.turns):
            q = turn.question if mode == "raw" else " ".join(history + [turn.question])
            yield f"{conv.conv_id}#{t}", conv.company, conv.page_id, q
            history.append(turn.question)


def evaluate(searcher, conversations, query_mode, cfg, scope, k=3):
    runs, qrels = {}, {}
    began = time.perf_counter()
    for qid, company, gold, q in turn_queries(conversations, query_mode):
        key = company if scope == "company" else "ALL"
        runs[qid] = searcher.page_ranking(q, key, cfg, pages=k)
        qrels[qid] = {gold}
    report = score_retrieval(runs, qrels, k=k)
    secs = time.perf_counter() - began
    return {
        "failure_at_k": report.retrieval_failure_rate,
        "mrr": report.mrr,
        "questions": report.queries,
        "ms_per_question": round(1000 * secs / max(1, report.queries), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default="plain", choices=["plain", "table_aware"])
    ap.add_argument("--scope", default="company", choices=["company", "global"])
    ap.add_argument("--method", default="bm25", choices=["bm25", "dense", "hybrid"])
    ap.add_argument("--query", default="raw", choices=["raw", "history"])
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--k", type=int, default=3, help="pages handed to the model")
    ap.add_argument("--all", action="store_true", help="run the full comparison grid")
    ap.add_argument("--no-trace", action="store_true", help="don't send scores to Langfuse")
    args = ap.parse_args()

    pages, conversations = load()
    print(f"{len(pages)} pages, {len(conversations)} dev conversations, "
          f"{sum(len(c.turns) for c in conversations)} turns")

    if args.all:
        grid = [
            (chunks, scope, method, query, rerank)
            for scope in ("company", "global")
            for chunks in ("plain", "table_aware")
            for method in ("bm25", "dense", "hybrid")
            for query in ("raw", "history")
            for rerank in (False,)
        ]
    else:
        grid = [(args.chunks, args.scope, args.method, args.query, args.rerank)]

    rows = []
    searchers = {}
    for chunks, scope, method, query, rerank in grid:
        key = (chunks, scope)
        if key not in searchers:
            need_dense = args.all or args.method in {"dense", "hybrid"}
            searchers[key] = Searcher(chunk_pages(pages, chunks, scope), need_dense=need_dense, need_rerank=args.rerank)
        cfg = SearchConfig(method=method, rerank=rerank)
        res = evaluate(searchers[key], conversations, query, cfg, scope, k=args.k)
        row = {"chunks": chunks, "scope": scope, "method": method, "query": query, "rerank": rerank, **res}
        rows.append(row)
        tag = f"search:{chunks}/{scope}/{method}/{query}" + ("+rerank" if rerank else "")
        Tracer(tag, {"chunks": chunks, "scope": scope, "method": method, "query": query, "rerank": rerank},
               on=not args.no_trace).finish_run(res)
        print(f"{chunks:12} {scope:8} {method:7} {query:8} rerank={rerank!s:5} "
              f"failure@{args.k}={res['failure_at_k']:.3f}  MRR={res['mrr']:.3f}  "
              f"{res['ms_per_question']} ms/q")

    OUT.mkdir(exist_ok=True)
    path = OUT / ("retrieval_grid.json" if args.all else "retrieval_last.json")
    path.write_text(json.dumps(rows, indent=1))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
