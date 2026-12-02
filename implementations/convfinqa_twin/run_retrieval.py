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
import math
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from aieng.advanced_rag.evaluation import score_retrieval  # noqa: E402

from twin.context import MEMORY_MODES, QUERY_MODES, PageMemory, build_query  # noqa: E402
from twin.data import load  # noqa: E402
from twin.runinfo import turns_frame  # noqa: E402
from twin.retrieval import SearchConfig, Searcher, chunk_pages  # noqa: E402
from twin.tracing import Tracer  # noqa: E402


OUT = Path(__file__).parent / "outputs"


def evaluate(searcher, conversations, query_mode, cfg, scope, k=3, memory="none", memory_weight=0.5):
    """Replay every conversation's questions through search (and page memory), judge pages only."""
    runs, qrels, ranks = {}, {}, []
    began = time.perf_counter()
    for conv in conversations:
        mem = PageMemory(memory, weight=memory_weight)
        key = conv.company if scope == "company" else "ALL"
        earlier: list[str] = []
        for t, turn in enumerate(conv.turns):
            q = build_query(query_mode, earlier, turn.question)
            found = mem.blend(searcher.page_ranking(q, key, cfg, pages=max(10, k)))
            ranks.append(found.index(conv.page_id) + 1 if conv.page_id in found else 0)  # 0 = not in the top 10
            runs[f"{conv.conv_id}#{t}"] = found[:k]
            qrels[f"{conv.conv_id}#{t}"] = {conv.page_id}
            earlier.append(turn.question)
    report = score_retrieval(runs, qrels, k=k)
    secs = time.perf_counter() - began
    n = max(1, len(ranks))
    return {
        "failure_at_k": report.retrieval_failure_rate,
        "mrr": report.mrr,
        "hit_at_1": round(sum(1 for r in ranks if 0 < r <= 1) / n, 4),
        "hit_at_3": round(sum(1 for r in ranks if 0 < r <= 3) / n, 4),
        "hit_at_5": round(sum(1 for r in ranks if 0 < r <= 5) / n, 4),
        "ndcg_at_5": round(sum(1 / math.log2(r + 1) for r in ranks if 0 < r <= 5) / n, 4),
        "questions": report.queries,
        "ms_per_question": round(1000 * secs / max(1, report.queries), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default="plain", choices=["plain", "table_aware"])
    ap.add_argument("--scope", default="company", choices=["company", "global"])
    ap.add_argument("--method", default="bm25", choices=["bm25", "dense", "hybrid"])
    ap.add_argument("--query", default="raw", choices=list(QUERY_MODES))
    ap.add_argument("--memory", default="none", choices=list(MEMORY_MODES))
    ap.add_argument("--memory-weight", type=float, default=0.5)
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--k", type=int, default=3, help="pages handed to the model")
    ap.add_argument("--all", action="store_true", help="run the full comparison grid")
    ap.add_argument("--sweep", action="store_true",
                    help="company scope, table_aware: query modes x memory x rerank (free); uses the tuning split")
    ap.add_argument("--no-trace", action="store_true", help="don't send scores to Langfuse")
    args = ap.parse_args()

    pages, conversations = load()
    print(f"{len(pages)} pages, {len(conversations)} dev conversations, "
          f"{sum(len(c.turns) for c in conversations)} turns")

    if args.sweep:
        from twin.runinfo import split_conversations

        conversations = split_conversations(conversations, "tune")
        print(f"sweep on the tuning split: {len(conversations)} conversations")
        grid = [("table_aware", "company", m, q, r, mem)
                for m in ("bm25", "hybrid") for q in QUERY_MODES for mem in MEMORY_MODES for r in (False, True)]
    elif args.all:
        grid = [
            (chunks, scope, method, query, rerank)
            for scope in ("company", "global")
            for chunks in ("plain", "table_aware")
            for method in ("bm25", "dense", "hybrid")
            for query in ("raw", "history")
            for rerank in (False,)
        ]
        grid = [g + ("none",) for g in grid]
    else:
        grid = [(args.chunks, args.scope, args.method, args.query, args.rerank, args.memory)]

    rows = []
    searchers = {}
    for chunks, scope, method, query, rerank, memory in grid:
        key = (chunks, scope)
        if key not in searchers:
            need_dense = args.all or args.sweep or args.method in {"dense", "hybrid"}
            searchers[key] = Searcher(chunk_pages(pages, chunks, scope), need_dense=need_dense, need_rerank=args.rerank or args.sweep)
        cfg = SearchConfig(method=method, rerank=rerank)
        res = evaluate(searchers[key], conversations, query, cfg, scope, k=args.k, memory=memory,
                       memory_weight=args.memory_weight)
        row = {"chunks": chunks, "scope": scope, "method": method, "query": query, "memory": memory, "rerank": rerank, **res}
        rows.append(row)
        tag = f"search:{chunks}/{scope}/{method}/{query}" + ("+rerank" if rerank else "") + (f"+mem" if memory != "none" else "")
        tracer = Tracer(tag, {"chunks": chunks, "scope": scope, "method": method, "query": query, "rerank": rerank,
                              "memory": memory}, on=not args.no_trace)
        tracer.finish_run(res)
        tracer.log_run({"run_id": f"{tag}-{time.strftime('%Y%m%d-%H%M%S')}", "k": args.k, **res},
                       dataset=turns_frame(conversations), dataset_name="convfinqa-tune" if args.sweep else "convfinqa-dev",
                       context="retrieval")
        print(f"{chunks:12} {scope:8} {method:7} {query:8} mem={memory:5} rerank={rerank!s:5} "
              f"failure@{args.k}={res['failure_at_k']:.3f}  MRR={res['mrr']:.3f}  "
              f"{res['ms_per_question']} ms/q")

    OUT.mkdir(exist_ok=True)
    path = OUT / ("retrieval_sweep.json" if args.sweep else "retrieval_grid.json" if args.all else "retrieval_last.json")
    path.write_text(json.dumps(rows, indent=1))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
