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
from twin.envfile import load_env  # noqa: E402
from twin.answer import ANSWER_SYSTEM, REWRITE_SYSTEM, VERIFY_SYSTEM, system_prompt  # noqa: E402
from twin.llm import LLM, FakeLLM  # noqa: E402
from twin import runinfo  # noqa: E402
from twin.replay import TwinConfig, as_rows, run_all, summarise  # noqa: E402
from twin.retrieval import SearchConfig, Searcher, chunk_pages  # noqa: E402
from twin.tracing import Tracer  # noqa: E402


OUT = Path(__file__).parent / "outputs"


def cost_fields(llm, conversations: int, big=None) -> dict:
    """What this run cost: calls, tokens and dollars, priced at the key's rates.

    Cached replies make no API call, so they cost $0 and only count as cached_calls.
    """
    cost = 0.0
    live = llm.live_calls + (big.live_calls if big else 0)
    if live:
        try:
            from aieng.advanced_rag import metering, spend

            cost = spend.price(metering.default_meter()).total
        except Exception:  # noqa: BLE001 - pricing is best-effort; fall back to Haiku list price
            cost = (llm.input_tokens * 0.10 + llm.output_tokens * 0.50 + (big.input_tokens * 2.0 + big.output_tokens * 10.0 if big else 0)) / 1e6
    return {
        "model_calls": live,
        "cached_calls": llm.cached_calls + (big.cached_calls if big else 0),
        "input_tokens": llm.input_tokens + (big.input_tokens if big else 0),
        "output_tokens": llm.output_tokens + (big.output_tokens if big else 0),
        "cost_usd": round(cost, 4),
        "cost_per_conversation_usd": round(cost / max(1, conversations), 5),
    }


def main() -> None:
    load_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="run", help="name for this run in results.csv")
    ap.add_argument("--n", type=int, default=100, help="conversations to replay (421 = all)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--split", default="all", choices=["tune", "heldout", "all"],
                    help="tune = the fixed 100-conversation tuning sample; heldout = the rest (final report); all = both")
    ap.add_argument("--overwrite", action="store_true", help="allow reusing a --tag that already has a saved run")
    ap.add_argument("--query", default="rewrite", choices=["raw", "history", "recent", "focus", "rewrite"])
    ap.add_argument("--memory", default="none", choices=["none", "pages"], help="carry the conversation's best pages forward")
    ap.add_argument("--answer", default="program", choices=["direct", "program"])
    ap.add_argument("--method", default="bm25", choices=["bm25", "dense", "hybrid"])
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--chunks", default="plain", choices=["plain", "table_aware"])
    ap.add_argument("--scope", default="company", choices=["company", "global"])
    ap.add_argument("--pages", type=int, default=3, help="pages pasted into the prompt")
    ap.add_argument("--carry", default="operands", choices=["operands", "expr"], help="what earlier turns show the model: operands, or operands + computed expression")
    ap.add_argument("--verify", action="store_true", help="program mode: re-check each operand against the page in a second call")
    ap.add_argument("--escalate", default=None, metavar="MODEL", help="re-answer turns the free router flags (abstain / ungrounded operand) with this stronger model, e.g. claude-sonnet-5-5")
    ap.add_argument("--escalate-pages", type=int, default=6)
    ap.add_argument("--page-rule", default="", choices=["", "first"], help="first: prompt rule for choosing between filing years of one company")
    ap.add_argument("--note", default="", help="one line on what this run changes and why; stored on the run and every trace")
    ap.add_argument("--abstain-retry", type=int, default=0, help="if the model abstains, retry once with this many pages (0 = off)")
    ap.add_argument("--family", default="anthropic", help="anthropic | google | openai | onprem")
    ap.add_argument("--model", default=None, help="override the generation model, e.g. claude-opus-5-5")
    ap.add_argument("--nulls", type=float, default=0.25, help="unanswerable questions, as a share of --n")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true", help="fake model: tests the plumbing for $0 (not traced)")
    ap.add_argument("--allow-dirty", action="store_true", help="run a paid experiment with uncommitted changes (not recommended)")
    ap.add_argument("--no-trace", action="store_true", help="don't send this run to Langfuse")
    args = ap.parse_args()

    out_file = OUT / f"run_{args.tag}.json"
    if out_file.exists() and not args.overwrite and not args.dry_run:
        sys.exit(f"{out_file.name} already exists. Pick a new --tag, or pass --overwrite to replace it.")

    if not args.dry_run and not args.allow_dirty:
        changed = runinfo.uncommitted()
        if changed:
            sys.exit("Commit first: a paid run's MLflow record points at the git commit, so it must be the code that runs.\n"
                     + "\n".join(changed[:15]) + "\n(--allow-dirty overrides; the run is then stamped -dirty)")

    pages, conversations = load()
    pool = runinfo.split_conversations(conversations, args.split)
    sample = random.Random(args.seed).sample(pool, min(args.n, len(pool)))
    nulls = make_null_conversations(conversations, pages, fraction=args.nulls * len(sample) / len(conversations))
    print(f"replaying {len(sample)} conversations ({sum(len(c.turns) for c in sample)} turns) "
          f"+ {len(nulls)} unanswerable questions")

    if args.dry_run:
        llm, model = FakeLLM(), "fake"
    else:
        from aieng.advanced_rag.models import choose_models

        models = choose_models(args.family, generation=args.model, show=True)
        llm, model = LLM(models.generation), models.generation.model

    big = None
    if args.escalate:
        big = FakeLLM() if args.dry_run else LLM(choose_models(args.family, generation=args.escalate).generation)
    need_dense = args.method in {"dense", "hybrid"}
    searcher = Searcher(chunk_pages(pages, args.chunks, args.scope), need_dense=need_dense, need_rerank=args.rerank)
    cfg = TwinConfig(
        query=args.query, memory=args.memory, answer=args.answer, scope=args.scope, pages_in_prompt=args.pages, carry=args.carry, verify=args.verify, page_rule=args.page_rule, abstain_retry_pages=args.abstain_retry, escalate_llm=big, escalate_pages=args.escalate_pages,
        search=SearchConfig(method=args.method, rerank=args.rerank),
    )

    settings = dict(model=model, query=args.query, memory=args.memory, answer=args.answer, method=args.method, rerank=args.rerank,
                    chunks=args.chunks, scope=args.scope, pages=args.pages, abstain_retry=args.abstain_retry, carry=args.carry, verify=args.verify, page_rule=args.page_rule, escalate=args.escalate, escalate_pages=args.escalate_pages, n=len(sample))
    ids = dict(config_id=runinfo.config_id(settings),
               prompt_hash=runinfo.prompt_hash(system_prompt("program", args.page_rule), REWRITE_SYSTEM, VERIFY_SYSTEM if args.verify else "", "escalate-v1" if args.escalate else ""),
               git_sha=runinfo.git_sha(), git_commit=runinfo.git_full(), sample_id=runinfo.sample_id(sample), split=args.split,
               run_id=f"{args.tag}-{time.strftime('%Y%m%d-%H%M%S')}")
    settings.update(ids)
    changes = runinfo.change_details(settings, args.note, OUT / "results.csv")
    settings.update(changes)
    tracer = Tracer(args.tag, settings, on=not (args.dry_run or args.no_trace))
    print("Langfuse tracing:", "ON" if tracer.lf else "off", "| MLflow tracing:", "ON" if tracer.mlflow else "off")

    began = time.perf_counter()
    records = run_all(sample + nulls, pages, searcher, llm, cfg, workers=args.workers, tracer=tracer)
    summary = summarise(records, pages)
    summary.update(tag=args.tag, model=model, query=args.query, memory=args.memory, answer=args.answer, method=args.method,
                   rerank=args.rerank, chunks=args.chunks, scope=args.scope, pages=args.pages, n=len(sample),
                   seconds=round(time.perf_counter() - began, 1), **ids, **changes)
    if args.answer == "program":
        from twin.contracts import ProgramReply, operation_mismatch, parse_reply

        replies = [parse_reply(r.raw_reply, True) for r in records if not r.is_null and r.raw_reply]
        replies = [x for x in replies if isinstance(x, ProgramReply) and not x.abstain]
        summary["operation_mismatch_rate"] = round(sum(operation_mismatch(x) for x in replies) / len(replies), 4) if replies else None
    summary.update(cost_fields(llm, len(sample), big))
    correct_turns = sum(1 for r in records if r.correct and not r.is_null)
    summary["cost_per_correct_turn_usd"] = round(summary["cost_usd"] / correct_turns, 5) if correct_turns else None
    summary["tokens_per_correct_turn"] = round((summary["input_tokens"] + summary["output_tokens"]) / correct_turns) if correct_turns else None

    OUT.mkdir(exist_ok=True)
    out_file.write_text(json.dumps({"summary": summary, "turns": as_rows(records)}, indent=1))
    table = OUT / "results.csv"
    rows = list(csv.DictReader(table.open())) if table.exists() else []
    fields = list(dict.fromkeys([*(rows[0].keys() if rows else []), *summary]))  # old columns + any new ones
    with table.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows([*rows, summary])

    link = tracer.finish_run(summary)
    run_url = tracer.log_run(summary, out_file, dataset=runinfo.turns_frame(sample), dataset_name=f"convfinqa-{args.split}",
                             context=args.split)

    width = max(len(k) for k in summary)
    for k, v in summary.items():
        print(f"{k:<{width}}  {v}")
    print(f"\nper-turn details: {out_file}\ncomparison table: {table}")
    print(f"\nthis run cost ${summary['cost_usd']:.4f} "
          f"({summary['model_calls']} model calls, {summary['cached_calls']} from cache at $0)")
    if not args.dry_run:
        try:
            from aieng.advanced_rag import spend

            print(spend.report())  # team key: budget left, spent so far
        except Exception:  # noqa: BLE001
            pass
    if tracer.mlflow_url and tracer.mlflow:
        print(f"MLflow traces: {tracer.mlflow_url}")
    if run_url:
        print(f"MLflow run: {run_url}")
    if link:
        print(f"Langfuse summary trace: {link}")
        print(f"Langfuse conversations: Sessions view, filter tag = {args.tag}")


if __name__ == "__main__":
    main()
