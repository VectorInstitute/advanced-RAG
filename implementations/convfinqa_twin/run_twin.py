"""Steps 3-5: replay conversations against the full pipeline and score them.

Examples (from ~/advanced-RAG):
    python implementations/convfinqa_twin/run_twin.py --dry-run --n 5                  # plumbing check, $0
    python implementations/convfinqa_twin/run_twin.py --tag baseline --query raw --answer direct
    python implementations/convfinqa_twin/run_twin.py --tag rewrite  --query rewrite --answer direct
    python implementations/convfinqa_twin/run_twin.py --tag calc     --query rewrite --answer program
Every run adds one row to outputs/results.csv, so the comparison table builds itself.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from twin.data import load, make_null_conversations  # noqa: E402
from twin.llm import LLM, FakeLLM  # noqa: E402
from twin.replay import TwinConfig, as_rows, run_all, summarise  # noqa: E402
from twin.retrieval import SearchConfig, Searcher, chunk_pages  # noqa: E402


OUT = Path(__file__).parent / "outputs"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="run", help="name for this run in results.csv")
    ap.add_argument("--n", type=int, default=100, help="conversations to replay (421 = all)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--query", default="rewrite", choices=["raw", "history", "rewrite"])
    ap.add_argument("--answer", default="program", choices=["direct", "program"])
    ap.add_argument("--method", default="bm25", choices=["bm25", "dense", "hybrid"])
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--chunks", default="plain", choices=["plain", "table_aware"])
    ap.add_argument("--scope", default="company", choices=["company", "global"])
    ap.add_argument("--pages", type=int, default=3, help="pages pasted into the prompt")
    ap.add_argument("--family", default="anthropic", help="anthropic | google | openai | onprem")
    ap.add_argument("--model", default=None, help="override the generation model, e.g. claude-opus-5-5")
    ap.add_argument("--nulls", type=float, default=0.25, help="unanswerable questions, as a share of --n")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true", help="fake model: tests the plumbing for $0")
    args = ap.parse_args()

    pages, conversations = load()
    sample = random.Random(args.seed).sample(conversations, min(args.n, len(conversations)))
    nulls = make_null_conversations(conversations, pages, fraction=args.nulls * len(sample) / len(conversations))
    print(f"replaying {len(sample)} conversations ({sum(len(c.turns) for c in sample)} turns) "
          f"+ {len(nulls)} unanswerable questions")

    if args.dry_run:
        llm, model = FakeLLM(), "fake"
    else:
        from aieng.advanced_rag.models import choose_models

        models = choose_models(args.family, generation=args.model, show=True)
        llm, model = LLM(models.generation), models.generation.model

    need_dense = args.method in {"dense", "hybrid"}
    searcher = Searcher(chunk_pages(pages, args.chunks, args.scope), need_dense=need_dense, need_rerank=args.rerank)
    cfg = TwinConfig(
        query=args.query, answer=args.answer, scope=args.scope, pages_in_prompt=args.pages,
        search=SearchConfig(method=args.method, rerank=args.rerank),
    )

    began = time.perf_counter()
    records = run_all(sample + nulls, pages, searcher, llm, cfg, workers=args.workers)
    summary = summarise(records)
    summary.update(tag=args.tag, model=model, query=args.query, answer=args.answer, method=args.method,
                   rerank=args.rerank, chunks=args.chunks, scope=args.scope, pages=args.pages, n=len(sample),
                   seconds=round(time.perf_counter() - began, 1))
    try:
        from aieng.advanced_rag import metering, spend

        summary["cost"] = spend.usage_line(metering.default_meter())
    except Exception:  # noqa: BLE001 - cost line is best-effort
        summary["cost"] = "n/a"

    OUT.mkdir(exist_ok=True)
    (OUT / f"run_{args.tag}.json").write_text(json.dumps({"summary": summary, "turns": as_rows(records)}, indent=1))
    table = OUT / "results.csv"
    new = not table.exists()
    with table.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary))
        if new:
            writer.writeheader()
        writer.writerow(summary)

    width = max(len(k) for k in summary)
    for k, v in summary.items():
        print(f"{k:<{width}}  {v}")
    print(f"\nper-turn details: {OUT / f'run_{args.tag}.json'}\ncomparison table: {table}")


if __name__ == "__main__":
    main()
