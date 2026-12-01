#!/usr/bin/env python3
"""Answer FinanceBench questions from retrieved table chunks and score the numbers.

One reader answers every question four ways, and only the context changes:

- ``closed_book``: no context, which measures what the model recalls about the filing.
- ``plain``: the top 10 dense chunks from plain 1,200-character windows.
- ``table_aware``: the top 10 dense chunks from table-aware chunking.
- ``gold_pages``: the pages FinanceBench's evidence names, which bounds what a
  perfect retriever would give the reader.

The reader ends its reply with an ``ANSWER:`` line, and ``numeric_answers.py``
scores it against the reference on the 52 questions whose reference is a bare
number, with the rules stated there. The two chunking arms answer the same
questions, so they are compared paired: an exact McNemar test and a bootstrap
95% interval on the difference in accuracy.

Every call goes through a cached, throttled, metered client, and each model
and arm is cached as one result, so a repeat run costs nothing. A model is one
argument: ``--model claude-haiku-5-5`` adds a row. A paid model prints its
estimate before the first call and stops once live spend passes it by half.

The chunk text comes from ``paired_retrieval.py``, which writes it to the local
cache. FinanceBench is licensed CC BY-NC 4.0, so replies stay in the local
cache. The committed files hold identifiers, verdicts, counts, costs, and
times, and no number a reply states, because a correct one equals the
reference.

Examples
--------
Answer on the on-prem model and on Gemini, then write the report::

    $ python answer_numeric.py run --model Qwen3_6-35B-A3B --per-minute 25
    $ python answer_numeric.py run --model gemini-3.5-flash-lite --per-minute 60
    $ python answer_numeric.py report --models Qwen3_6-35B-A3B gemini-3.5-flash-lite
"""

from __future__ import annotations

import argparse
import contextvars
import hashlib
import json
import os
import re
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from aieng.advanced_rag.cache import CacheKey, TieredResultCache
from aieng.advanced_rag.cache.paths import root as cache_root
from aieng.advanced_rag.corpora.financebench import FINANCEBENCH_COMMIT, FinanceQuery, load_queries
from aieng.advanced_rag.evaluation.multihop import mcnemar_exact, paired_bootstrap
from numeric_answers import (
    change_question,
    percent_question,
    question_scale,
    reference_quantity,
    score_numeric,
    stated_precision,
)
from paired_retrieval import CONTEXT_K, EMBEDDER, RI_ID, contexts_path, default_root


HERE = Path(__file__).resolve().parent
ARMS = ("closed_book", "plain", "table_aware", "gold_pages")
#: Single-run arms on the numeric questions only. ``plain_pages`` gives the reader
#: the whole page behind each of the top 10 plain chunks, in rank order, and
#: ``plain_long`` is its length control: plain chunks in rank order up to the same
#: character cap.
EXTRA_ARMS = ("plain_pages", "plain_long")
#: Gold pages can be long; the reader sees at most this many characters of them.
GOLD_CHAR_CAP = 30_000
#: A run stops once live spend passes its estimate by this share of it.
OVERRUN = 0.5
MAX_TOKENS = 1024
CACHE_NAME = "ri3-numeric-answers"

READER = """You answer a question about one company filing, {filing}, using only the excerpts below.

{excerpts}

Question: {question}

Work out the answer in a few lines. Then end with one line that starts with `ANSWER:`. For a number, write it with its unit or scale, such as `ANSWER: $4,812 million` or `ANSWER: 12.6%`, and write a negative value with a minus sign. If the excerpts do not hold what you need, end with `ANSWER: NOT STATED`."""

CLOSED_BOOK = """You answer a question about one company filing, {filing}, from what you know. You have no excerpts from it.

Question: {question}

Work out the answer in a few lines. Then end with one line that starts with `ANSWER:`. For a number, write it with its unit or scale, such as `ANSWER: $4,812 million` or `ANSWER: 12.6%`, and write a negative value with a minus sign. If you are unsure, give your best estimate."""

PROMPT_VERSION = hashlib.sha256((READER + CLOSED_BOOK).encode()).hexdigest()[:12]


def gold_pages_text(query: FinanceQuery, root: Path) -> str:
    """Return the gold pages' text, capped at :data:`GOLD_CHAR_CAP` characters."""
    parts = []
    for page in query.gold_pages:
        path = root / query.doc_id / "pages" / f"p{page:03d}.md"
        if path.is_file():
            parts.append(f"[page {page}]\n{path.read_text(encoding='utf-8')}")
    return "\n\n".join(parts)[:GOLD_CHAR_CAP]


_PAGE_MAPS: dict[str, dict[str, frozenset[int]]] = {}
#: Per filing: each plain chunk's character span, and each page's item spans.
_SPANS: dict[str, tuple[dict[str, tuple[int, int]], dict[int, list[tuple[int, int]]]]] = {}


def _plain_filing(doc_id: str, root: Path) -> None:
    """Chunk one filing with plain windows and keep its page map and spans."""
    from aieng.advanced_rag.retrieval.filings import chunk_filing, item_pages, load_document  # noqa: PLC0415

    filing = chunk_filing(doc_id, load_document(root / doc_id), strategy="plain", max_chars=1200)
    pages: dict[int, list[tuple[int, int]]] = {}
    for item, page in zip(filing.items, item_pages(filing.items), strict=True):
        pages.setdefault(page, []).append((item.start, item.end))
    _PAGE_MAPS[doc_id] = filing.pages
    _SPANS[doc_id] = ({c.chunk_id: (c.start, c.end) for c in filing.chunks}, pages)


def chunk_page_map(doc_id: str, root: Path) -> dict[str, frozenset[int]]:
    """Return the zero-based pages each plain chunk of a filing covers."""
    if doc_id not in _PAGE_MAPS:
        _plain_filing(doc_id, root)
    return _PAGE_MAPS[doc_id]


def _merged(spans: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return character spans with overlaps joined, in order."""
    out: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if out and start <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out


def gold_page_shares(query: FinanceQuery, shown: Sequence[str], root: Path) -> list[float]:
    """Return the share of each gold page's text that a context shows.

    A page shown whole counts as 1. For plain chunks, the share is the part of
    the page's serialised items that the chunks' spans overlap, so a chunk
    that only touches a page counts for little.
    """
    if query.doc_id not in _SPANS:
        _plain_filing(query.doc_id, root)
    chunk_spans, page_spans = _SPANS[query.doc_id]
    covered = _merged([chunk_spans[item] for item in shown if item in chunk_spans])
    shares = []
    for page in query.gold_pages:
        if f"{query.doc_id}::p{page:03d}" in shown:
            shares.append(1.0)
            continue
        spans = _merged(page_spans.get(page, []))
        total = sum(end - start for start, end in spans)
        overlap = sum(max(0, min(e, ce) - max(s, cs)) for s, e in spans for cs, ce in covered)
        shares.append(overlap / total if total else 0.0)
    return shares


def expanded_pages(query: FinanceQuery, chunk_ids: Sequence[str], root: Path) -> tuple[str, list[str]]:
    """Return the pages behind ranked chunks, in rank order, capped like the gold pages.

    Each chunk's pages are added the first time a chunk reaches them, and pages
    stop once the next one would pass :data:`GOLD_CHAR_CAP` characters.
    """
    covers = chunk_page_map(query.doc_id, root)
    order: list[int] = []
    for chunk_id in chunk_ids:
        for page in sorted(covers.get(chunk_id, ())):
            if page not in order:
                order.append(page)
    parts: list[str] = []
    shown: list[str] = []
    used = 0
    for page in order:
        path = root / query.doc_id / "pages" / f"p{page:03d}.md"
        if not path.is_file():
            continue
        text = f"[page {page}]\n{path.read_text(encoding='utf-8')}"
        if parts and used + len(text) > GOLD_CHAR_CAP:
            break
        parts.append(text)
        shown.append(f"{query.doc_id}::p{page:03d}")
        used += len(text)
    return "\n\n".join(parts)[:GOLD_CHAR_CAP], shown


def arm_queries(arm: str, queries: Sequence[FinanceQuery]) -> list[FinanceQuery]:
    """Return the questions an arm answers; a single-run arm takes the numeric ones."""
    if arm in EXTRA_ARMS:
        return [q for q in queries if reference_quantity(q.answer) is not None]
    return list(queries)


def load_contexts(strategy: str) -> dict[str, list[dict[str, Any]]]:
    """Return the dense chunk texts that match ``outputs/paired_retrieval.json``.

    The paired report names each chunking's ranking by digest, and the contexts
    file must carry the same digest, so the reader and the retrieval scores
    always describe one ranking.
    """
    paired = json.loads((HERE / "outputs" / "paired_retrieval.json").read_text(encoding="utf-8"))
    if paired["k"] != CONTEXT_K:
        raise SystemExit(f"paired_retrieval.json scores k={paired['k']}, but the reader takes the top {CONTEXT_K}")
    digest = paired["rankings"][strategy]
    path = contexts_path(strategy, digest, paired["max_chars"])
    if not path.is_file():
        raise SystemExit(f"{path} is missing: run `paired_retrieval.py run --strategy {strategy}` first")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["ranking_sha256"] != digest:
        raise SystemExit(f"{path} holds another ranking than paired_retrieval.json")
    return dict(payload["queries"])


def numbered(chunks: Sequence[Mapping[str, Any]]) -> str:
    """Return chunks as numbered excerpts."""
    return "\n\n".join(f"[{i + 1}]\n{c['text']}" for i, c in enumerate(chunks))


def up_to_cap(chunks: Sequence[Mapping[str, Any]], cap: int = GOLD_CHAR_CAP) -> list[Mapping[str, Any]]:
    """Return ranked chunks while their numbered excerpts fit in ``cap`` characters."""
    kept: list[Mapping[str, Any]] = []
    for chunk in chunks:
        if kept and len(numbered([*kept, chunk])) > cap:
            break
        kept.append(chunk)
    return kept


def build_prompts(arm: str, queries: Sequence[FinanceQuery], root: Path) -> dict[str, dict[str, Any]]:
    """Return each question's prompt, the ids it shows, and its context length."""
    contexts: dict[str, Any] = {}
    if arm in ("plain", "table_aware", "plain_pages", "plain_long"):
        contexts = load_contexts("table_aware" if arm == "table_aware" else "plain")
    prompts: dict[str, dict[str, Any]] = {}
    for query in queries:
        shown: list[str] = []
        excerpts = ""
        if arm == "closed_book":
            text = CLOSED_BOOK.format(filing=query.doc_id, question=query.question)
        else:
            if arm == "gold_pages":
                excerpts = gold_pages_text(query, root)
                shown = [f"{query.doc_id}::p{p:03d}" for p in query.gold_pages]
            elif arm == "plain_pages":
                ranked = [c["chunk_id"] for c in contexts[query.query_id][:CONTEXT_K]]
                excerpts, shown = expanded_pages(query, ranked, root)
            else:
                ranked_chunks = contexts[query.query_id]
                chunks = up_to_cap(ranked_chunks) if arm == "plain_long" else ranked_chunks[:CONTEXT_K]
                excerpts = numbered(chunks)
                shown = [c["chunk_id"] for c in chunks]
            text = READER.format(filing=query.doc_id, excerpts=excerpts, question=query.question)
        prompts[query.query_id] = {"prompt": text, "shown": shown, "chars": len(excerpts)}
    return prompts


class SpendGuard:
    """Stop live calls once their cost passes a ceiling, counted from metered usage."""

    def __init__(self, model: str, ceiling: float | None) -> None:
        from aieng.advanced_rag import metering, spend  # noqa: PLC0415

        self.metering = metering
        self.rate = spend.price_of(model, spend.OFFLINE_PRICES) or spend.price_of(model)
        self.ceiling = ceiling
        self.spent = 0.0
        self.lock = threading.Lock()

    def after(self, model: str | None, usage: Any) -> None:
        """Add one live call's cost, at the called model's rate."""
        from aieng.advanced_rag import spend  # noqa: PLC0415

        rate = (spend.price_of(model, spend.OFFLINE_PRICES) or spend.price_of(model)) if model else self.rate
        if rate is not None:
            with self.lock:
                self.spent += rate.cost_of(usage)

    def before(self, model: str | None) -> None:  # noqa: ARG002 - the hook's signature
        """Stop the next call once spend has passed the ceiling."""
        if self.ceiling is not None and self.spent >= self.ceiling:
            raise self.metering.RunStopped(f"live spend ${self.spent:.2f} passed the ceiling ${self.ceiling:.2f}")

    def __enter__(self) -> SpendGuard:
        """Register both hooks."""
        self.metering.add_call_hook(self.after)
        self.metering.add_pre_call_hook(self.before)
        return self

    def __exit__(self, *exc: object) -> None:
        """Remove both hooks."""
        self.metering.remove_call_hook(self.after)
        self.metering.remove_pre_call_hook(self.before)


def estimate(model: str, prompts: Mapping[str, Mapping[str, Any]]) -> float | None:
    """Return a dollar estimate: prompt characters / 4, and 300 output tokens."""
    from aieng.advanced_rag import spend  # noqa: PLC0415

    rate = spend.price_of(model, spend.OFFLINE_PRICES) or spend.price_of(model)
    if rate is None:
        return None
    tokens_in = sum(len(p["prompt"]) for p in prompts.values()) // 4
    return float(rate.cost(tokens_in, 300 * len(prompts)))


def governed_client(per_minute: int, env_file: Path | None = None) -> Any:
    """Return a proxy client that caches, throttles, and meters every call.

    The key is read from ``env_file``, the nearest ``.env``, or the environment,
    and never printed.
    """
    from aieng.advanced_rag.graphrag.proxy import RateLimiter, ResponseCache, govern  # noqa: PLC0415
    from aieng.advanced_rag.proxy import find_env_file, resolve_api_key, resolve_base_url  # noqa: PLC0415
    from openai import OpenAI  # noqa: PLC0415

    env = env_file or find_env_file(HERE)
    return govern(
        OpenAI(base_url=resolve_base_url(env), api_key=resolve_api_key(env), max_retries=0, timeout=600.0),
        cache=ResponseCache(Path(cache_root()) / "responses" / f"{CACHE_NAME}.sqlite"),
        limiter=RateLimiter(per_minute=per_minute),
    )


def ask(client: Any, model: str, prompt: str) -> dict[str, Any]:
    """Send one prompt and return the reply with its tokens and time."""
    from aieng.advanced_rag.metering import usage_of  # noqa: PLC0415
    from aieng.advanced_rag.models import request_params  # noqa: PLC0415

    params = request_params(model, max_tokens=MAX_TOKENS)
    # govern adds the thinking switch per call, so leaving it out here keeps it
    # out of the cache key.
    params.pop("extra_body", None)
    began = time.perf_counter()
    response = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}], **params)
    usage = usage_of(response)
    text = response.choices[0].message.content or ""
    return {
        "reply": re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip(),
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "seconds": round(time.perf_counter() - began, 2),
    }


def parallel(function: Callable[[Any], Any], items: Sequence[Any], workers: int) -> list[Any]:
    """Map over threads, each in a copy of the caller's context so metering follows."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(contextvars.copy_context().run, function, item) for item in items]
        return [f.result() for f in futures]


def answer_key(model: str, arm: str, prompts: Mapping[str, Mapping[str, Any]]) -> CacheKey:
    """Return the cache key for one model and arm, tied to the exact prompts."""
    # The digest covers what the model sees, so bookkeeping fields leave the key alone.
    sent = {qid: {"prompt": p["prompt"], "shown": p["shown"]} for qid, p in prompts.items()}
    digest = hashlib.sha256(json.dumps(sent, sort_keys=True).encode()).hexdigest()
    return CacheKey(
        ri_id=RI_ID,
        artifact_type="numeric-answers",
        producer_id="answer_numeric",
        config={
            "dataset_commit": FINANCEBENCH_COMMIT,
            "model": model,
            "arm": arm,
            "prompt_version": PROMPT_VERSION,
            "prompts_sha256": digest,
            "max_tokens": MAX_TOKENS,
        },
    )


def run_arm(  # noqa: PLR0917 - one call per model and arm, read in that order
    client: Any,
    model: str,
    arm: str,
    queries: Sequence[FinanceQuery],
    root: Path,
    workers: int,
    *,
    compute: bool = True,
) -> dict[str, Any]:
    """Answer every question for one model and arm, through the artifact cache.

    The returned value adds ``chars``, each question's context length in
    characters, rebuilt from the prompts.
    """
    prompts = build_prompts(arm, queries, root)
    key = answer_key(model, arm, prompts)
    cache = TieredResultCache()
    chars = {qid: p["chars"] for qid, p in prompts.items()}
    if not compute:
        hit = cache.get(key)
        if hit is None:
            raise SystemExit(f"no cached answers for {model} / {arm}: run `answer_numeric.py run --model {model}`")
        return {**dict(hit.value), "chars": chars}

    def compute_arm() -> dict[str, Any]:
        order = [q.query_id for q in queries]
        replies = parallel(lambda qid: ask(client(), model, prompts[qid]["prompt"]), order, workers)
        return {
            "model": model,
            "arm": arm,
            "records": {
                qid: {**reply, "shown": prompts[qid]["shown"]} for qid, reply in zip(order, replies, strict=True)
            },
        }

    return {**dict(cache.load_or_compute(key, compute_arm).value), "chars": chars}


#: The judge for prose references: on-prem, free, and from neither reader's family.
JUDGE_MODEL = "gpt-oss-120b"


def judge_key(judge: str, model: str, arm: str, answers_digest: str) -> CacheKey:
    """Return the cache key for one judge's verdicts on one model and arm."""
    return CacheKey(
        ri_id=RI_ID,
        artifact_type="prose-judgements",
        producer_id="answer_numeric",
        config={"judge": judge, "model": model, "arm": arm, "answers_sha256": answers_digest},
    )


def judge_arm(  # noqa: PLR0917 - mirrors run_arm
    client: Any,
    judge: str,
    model: str,
    arm: str,
    queries: Sequence[FinanceQuery],
    root: Path,
    workers: int,
    *,
    compute: bool = True,
) -> dict[str, Any]:
    """Judge each prose-reference reply against its reference, through the cache.

    These are model labels: a judge model decides whether the reply states the
    same thing as FinanceBench's reference. No evidence is shown to the judge.
    """
    from aieng.advanced_rag.evaluation.answers import judge_answer  # noqa: PLC0415

    value = run_arm(None, model, arm, queries, root, 1, compute=False)
    prose = [q for q in queries if reference_quantity(q.answer) is None]
    digest = hashlib.sha256(
        json.dumps({q.query_id: value["records"][q.query_id]["reply"] for q in prose}, sort_keys=True).encode()
    ).hexdigest()
    key = judge_key(judge, model, arm, digest)
    cache = TieredResultCache()
    if not compute:
        hit = cache.get(key)
        return dict(hit.value) if hit is not None else {}

    def one(query: FinanceQuery) -> dict[str, Any]:
        verdict = judge_answer(
            query.query_id,
            query.question,
            value["records"][query.query_id]["reply"],
            query.answer,
            [],
            lambda prompt: ask(client(), judge, prompt)["reply"],
        )
        return {"correct": verdict.correct, "abstained": verdict.abstained}

    def compute_all() -> dict[str, Any]:
        rows = parallel(one, prose, workers)
        return {"judge": judge, "verdicts": {q.query_id: r for q, r in zip(prose, rows, strict=True)}}

    return dict(cache.load_or_compute(key, compute_all).value)


def score_records(value: Mapping[str, Any], queries: Sequence[FinanceQuery]) -> dict[str, dict[str, Any]]:
    """Score each reply that has a numeric reference."""
    scored: dict[str, dict[str, Any]] = {}
    for query in queries:
        record = value["records"][query.query_id]
        reference = reference_quantity(query.answer)
        row: dict[str, Any] = {"numeric": reference is not None}
        if reference is not None:
            verdict = score_numeric(
                record["reply"],
                reference,
                unit=question_scale(query.question),
                percent=percent_question(query.question),
                precision=stated_precision(query.question),
                change=change_question(query.question),
            )
            row.update(
                verdict=verdict.verdict,
                correct=verdict.correct,
                source=verdict.source,
            )
        scored[query.query_id] = row
    return scored


def command_run(args: argparse.Namespace) -> int:
    """Answer every question on one model, arm by arm, printing an estimate first."""
    queries = load_queries()
    root = args.root or default_root()
    arms = args.arms
    prompts = {arm: build_prompts(arm, arm_queries(arm, queries), root) for arm in arms}
    total = [estimate(args.model, p) for p in prompts.values()]
    known = [t for t in total if t is not None]
    dollars = sum(known) if known else None
    calls = sum(len(p) for p in prompts.values())
    print(
        f"{args.model}: {calls} calls over {len(arms)} arms, "
        + (f"est. ${dollars:.2f} before caching" if dollars is not None else "no price known")
    )
    ceiling = None if not dollars else max(dollars * (1 + OVERRUN), 0.05)
    if dollars and args.cap is not None and dollars > args.cap:
        print(f"estimate exceeds --cap ${args.cap:.2f}; stopping")
        return 1
    lock = threading.Lock()
    holder: dict[str, Any] = {}

    def client() -> Any:
        with lock:
            if "client" not in holder:
                holder["client"] = governed_client(args.per_minute, args.env_file)
            return holder["client"]

    def judge_client() -> Any:
        # The judge is another model, so it gets its own request budget.
        with lock:
            if "judge" not in holder:
                holder["judge"] = governed_client(args.judge_per_minute, args.env_file)
            return holder["judge"]

    with SpendGuard(args.model, ceiling) as guard:
        for arm in arms:
            began = time.perf_counter()
            asked = arm_queries(arm, queries)
            value = run_arm(client, args.model, arm, asked, root, args.workers)
            scored = score_records(value, asked)
            numeric = [r for r in scored.values() if r["numeric"]]
            right = sum(r["correct"] for r in numeric)
            print(
                f"  {arm}: {right}/{len(numeric)} numeric correct, "
                f"{time.perf_counter() - began:.0f} s, live spend so far ${guard.spent:.4f}"
            )
        if args.judge:
            for arm in (a for a in arms if a not in EXTRA_ARMS):
                judged = judge_arm(judge_client, args.judge, args.model, arm, queries, root, args.workers)
                right = sum(v["correct"] for v in judged["verdicts"].values())
                print(f"  {arm}: {right}/{len(judged['verdicts'])} prose replies judged correct by {args.judge}")
    ledger = holder["client"].ledger.to_dict() if "client" in holder else {}
    print(f"ledger: {json.dumps(ledger)}")
    print(f"live spend ${guard.spent:.4f}")
    return 0


def paired(a: Sequence[bool], b: Sequence[bool]) -> dict[str, Any]:
    """Compare arm ``b`` with arm ``a``: McNemar and a 95% interval on b minus a."""
    test = mcnemar_exact(a, b)
    boot = paired_bootstrap([float(x) for x in b], [float(x) for x in a], samples=10_000, seed=0)
    return {
        "only_first": test.only_a,
        "only_second": test.only_b,
        "mcnemar_p": round(test.p_value, 4),
        "difference": round(boot.mean_difference, 4),
        "low": round(boot.low, 4),
        "high": round(boot.high, 4),
    }


def scorecard_record(  # noqa: PLR0917 - one field group per argument
    query: FinanceQuery,
    model: str,
    arm: str,
    record: Mapping[str, Any],
    row: Mapping[str, Any],
    dollars: float | None,
    reached: bool | None = None,
    chars: int | None = None,
) -> dict[str, Any]:
    """Return one per-question record in the shared scorecard's field names.

    The record carries the verdict and no value: neither the reader's number,
    which equals the reference on a correct answer, nor the reference.
    FinanceBench is CC BY-NC 4.0, and a local run rebuilds both from the
    cached replies. On a prose reference, ``correct`` and ``refused`` are the
    judge's model labels, or None and False when no judge ran. ``reached`` is
    whether a gold page was among the chunks shown, from the paired retrieval
    run; the gold-pages arm always reaches it and the closed-book arm never
    does.
    """
    return {
        "question_id": query.query_id,
        "arm": arm,
        "model": model,
        "answerable": True,
        "gold_ids": [f"{query.doc_id}::p{p:03d}" for p in query.gold_pages],
        "retrieved_ids": list(record["shown"]),
        "evidence_reached": reached,
        "answer": "",
        "gold_answer": "",
        "correct": row.get("correct") if row["numeric"] else row.get("judged_correct"),
        "refused": row.get("verdict") == "abstained" if row["numeric"] else bool(row.get("judged_abstained")),
        "judge": "numeric_answers.score_numeric (1% or rounding tolerance)"
        if row["numeric"]
        else (f"{row['judge']} (model label)" if "judge" in row else ""),
        "calls": 1,
        "prompt_tokens": record["prompt_tokens"],
        "completion_tokens": record["completion_tokens"],
        "dollars": dollars,
        "seconds": record["seconds"],
        "context_tokens": None,
        "cited_ids": [],
        "extra": {
            "verdict": row.get("verdict"),
            "category": query.category,
            "answer_source": row.get("source"),
            "context_chars": chars,
        },
    }


def evidence_reached(arm: str, qid: str, retrieval: Mapping[str, Any]) -> bool:
    """Return whether the reader was shown a gold page for this question."""
    if arm in ("closed_book", "gold_pages"):
        return arm == "gold_pages"
    return bool(retrieval[qid][f"{arm}/dense"]["hit_at_k"])


def score_model(
    model: str, queries: Sequence[FinanceQuery], root: Path, judge: str, retrieval: Mapping[str, Any]
) -> tuple[dict[str, dict[str, dict[str, Any]]], list[str]]:
    """Score every cached arm of one model and return the rows and scorecard lines."""
    from aieng.advanced_rag import spend  # noqa: PLC0415

    rate = spend.price_of(model, spend.OFFLINE_PRICES)
    arms: dict[str, dict[str, dict[str, Any]]] = {}
    lines = []
    for arm in ARMS:
        value = run_arm(None, model, arm, queries, root, 1, compute=False)
        arms[arm] = score_records(value, queries)
        judged = judge_arm(None, judge, model, arm, queries, root, 1, compute=False)
        for qid, verdict in judged.get("verdicts", {}).items():
            # The judge marks a few replies both correct and declined; one it marks
            # correct gave the answer, so it does not count as a refusal.
            declined = verdict["abstained"] and not verdict["correct"]
            arms[arm][qid].update(judged_correct=verdict["correct"], judged_abstained=declined, judge=judge)
        for query in queries:
            record = value["records"][query.query_id]
            row = arms[arm][query.query_id]
            dollars = rate.cost(record["prompt_tokens"], record["completion_tokens"]) if rate else None
            reached = evidence_reached(arm, query.query_id, retrieval)
            chars = value["chars"][query.query_id]
            row["chars"] = chars
            lines.append(json.dumps(scorecard_record(query, model, arm, record, row, dollars, reached, chars)))
    return arms, lines


def summarise(
    arms: Mapping[str, Mapping[str, Mapping[str, Any]]],
    numeric_ids: Sequence[str],
    prose_ids: Sequence[str],
    retrieval: Mapping[str, Any],
    judge: str,
    *,
    gold_page_counts: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Return accuracy, verdict counts, paired comparisons, and failure stages.

    ``gold_page_counts`` splits numeric accuracy by how many pages a question's
    evidence names, since a ratio often needs a figure from each of two pages.
    """
    summary: dict[str, Any] = {"arms": {}, "verdicts": {}, "paired": {}, "stages": {}}
    for arm, scored in arms.items():
        right = sum(scored[q]["correct"] for q in numeric_ids)
        summary["arms"][arm] = {
            "correct": right,
            "accuracy": round(right / len(numeric_ids), 4),
            "mean_context_chars": round(sum(scored[q].get("chars", 0) for q in numeric_ids) / len(numeric_ids)),
            "mean_context_chars_all": round(sum(r.get("chars", 0) for r in scored.values()) / len(scored)),
        }
        counts: dict[str, int] = {}
        for q in numeric_ids:
            counts[scored[q]["verdict"]] = counts.get(scored[q]["verdict"], 0) + 1
        summary["verdicts"][arm] = dict(sorted(counts.items()))
    vector = {arm: [bool(arms[arm][q]["correct"]) for q in numeric_ids] for arm in ARMS}
    summary["paired"]["table_aware_vs_plain"] = paired(vector["plain"], vector["table_aware"])
    summary["paired"]["gold_pages_vs_table_aware"] = paired(vector["table_aware"], vector["gold_pages"])
    summary["paired"]["plain_vs_closed_book"] = paired(vector["closed_book"], vector["plain"])
    for arm in ("plain", "table_aware"):
        stage = {"correct": 0, "evidence_missed": 0, "answer_wrong_with_evidence": 0}
        for q in numeric_ids:
            if arms[arm][q]["correct"]:
                stage["correct"] += 1
            elif not evidence_reached(arm, q, retrieval):
                stage["evidence_missed"] += 1
            else:
                stage["answer_wrong_with_evidence"] += 1
        summary["stages"][arm] = stage
    if gold_page_counts:
        by_pages: dict[str, dict[str, str]] = {}
        for arm in ARMS:
            split: dict[str, list[int]] = {}
            for q in numeric_ids:
                tally = split.setdefault(str(gold_page_counts[q]), [0, 0])
                tally[0] += int(bool(arms[arm][q]["correct"]))
                tally[1] += 1
            by_pages[arm] = {pages: f"{right}/{total}" for pages, (right, total) in sorted(split.items())}
        summary["by_gold_pages"] = by_pages
    if prose_ids and all("judged_correct" in arms[arm][q] for arm in ARMS for q in prose_ids):
        prose = {arm: [bool(arms[arm][q]["judged_correct"]) for q in prose_ids] for arm in ARMS}
        summary["prose_model_labels"] = {
            "judge": judge,
            "queries": len(prose_ids),
            "arms": {arm: sum(v) for arm, v in prose.items()},
            "declined": {arm: sum(bool(arms[arm][q]["judged_abstained"]) for q in prose_ids) for arm in ARMS},
            "table_aware_vs_plain": paired(prose["plain"], prose["table_aware"]),
            "gold_pages_vs_table_aware": paired(prose["table_aware"], prose["gold_pages"]),
        }
    summary["per_query"] = {q: {arm: arms[arm][q]["verdict"] for arm in ARMS} for q in numeric_ids}
    return summary


def pages_shown(query: FinanceQuery, shown: Sequence[str], root: Path) -> set[int]:
    """Return the zero-based pages a context covers, from page or plain chunk ids."""
    pages: set[int] = set()
    covers: dict[str, frozenset[int]] | None = None
    for item in shown:
        _, _, tail = item.rpartition("::")
        if tail.startswith("p") and tail[1:].isdigit():
            pages.add(int(tail[1:]))
        else:
            covers = covers if covers is not None else chunk_page_map(query.doc_id, root)
            pages |= set(covers.get(item, ()))
    return pages


def single_run_summary(
    model: str,
    queries: Sequence[FinanceQuery],
    root: Path,
    arms: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> dict[str, Any]:
    """Score each cached single-run arm against the plain and gold-page arms.

    One run each, with no repeats, kept to locate the bottleneck. Besides
    accuracy it counts how often the context reaches every gold page (any
    overlap), how often it shows at least half of every gold page's text, and
    how many characters it spends, with the plain top 10 and the gold pages as
    baselines. For whole pages it also says why a gold page was left out: no
    top-10 chunk reached it, or the character cap stopped before it.
    """
    numeric = arm_queries(EXTRA_ARMS[0], queries)
    ids = [q.query_id for q in numeric]

    def coverage(value: Mapping[str, Any]) -> tuple[list[bool], list[bool]]:
        reached, half = [], []
        for query in numeric:
            shown = value["records"][query.query_id]["shown"]
            reached.append(set(query.gold_pages) <= pages_shown(query, shown, root))
            half.append(all(share >= 0.5 for share in gold_page_shares(query, shown, root)))
        return reached, half

    def correct_where(correct: Sequence[bool], mask: Sequence[bool]) -> int:
        return sum(c for c, m in zip(correct, mask, strict=True) if m)

    # The plain arm was answered on all 150 questions, which is its cache key.
    plain_value = run_arm(None, model, "plain", queries, root, 1, compute=False)
    gold_value = run_arm(None, model, "gold_pages", queries, root, 1, compute=False)
    plain_correct = [bool(arms["plain"][q]["correct"]) for q in ids]
    gold_correct = [bool(arms["gold_pages"][q]["correct"]) for q in ids]
    plain_reached, plain_half = coverage(plain_value)
    out: dict[str, Any] = {
        "plain": {
            "correct": sum(plain_correct),
            "all_gold_pages_shown": sum(plain_reached),
            "every_gold_page_half_shown": sum(plain_half),
            "correct_when_every_gold_page_half_shown": correct_where(plain_correct, plain_half),
            "mean_context_chars": round(sum(plain_value["chars"][q] for q in ids) / len(ids)),
        },
        "gold_pages": {
            "correct": sum(gold_correct),
            "mean_context_chars": round(sum(gold_value["chars"][q] for q in ids) / len(ids)),
        },
    }
    vectors: dict[str, list[bool]] = {}
    for arm in EXTRA_ARMS:
        try:
            value = run_arm(None, model, arm, numeric, root, 1, compute=False)
        except SystemExit:
            continue
        scored = score_records(value, numeric)
        correct = [bool(scored[q]["correct"]) for q in ids]
        vectors[arm] = correct
        reached, half = coverage(value)
        split: dict[str, list[int]] = {}
        for query, right in zip(numeric, correct, strict=True):
            tally = split.setdefault(str(len(query.gold_pages)), [0, 0])
            tally[0] += int(right)
            tally[1] += 1
        out[arm] = {
            "runs": 1,
            "queries": len(ids),
            "correct": sum(correct),
            "all_gold_pages_shown": sum(reached),
            "correct_when_all_gold_shown": correct_where(correct, reached),
            "every_gold_page_half_shown": sum(half),
            "correct_when_every_gold_page_half_shown": correct_where(correct, half),
            "mean_items_shown": round(sum(len(value["records"][q]["shown"]) for q in ids) / len(ids), 2),
            "mean_context_chars": round(sum(value["chars"][q] for q in ids) / len(ids)),
            "mean_prompt_tokens": round(sum(value["records"][q]["prompt_tokens"] for q in ids) / len(ids)),
            "by_gold_pages": {k: f"{r}/{t}" for k, (r, t) in sorted(split.items())},
            "vs_plain": paired(plain_correct, correct),
            "gold_pages_vs_this": paired(correct, gold_correct),
            "verdicts": {
                v: sum(1 for q in ids if scored[q]["verdict"] == v) for v in sorted({scored[q]["verdict"] for q in ids})
            },
        }
        if arm == "plain_pages":
            missed = dropped = dropped_gap = 0
            for i, query in enumerate(numeric):
                shown = pages_shown(query, value["records"][query.query_id]["shown"], root)
                absent = set(query.gold_pages) - shown
                if not absent:
                    continue
                if absent - pages_shown(query, plain_value["records"][query.query_id]["shown"], root):
                    missed += 1
                else:
                    # The top 10 reached every gold page, and the cap cut one off.
                    dropped += 1
                    dropped_gap += int(gold_correct[i] and not correct[i])
            out[arm]["gold_page_missed_by_top_10"] = missed
            out[arm]["gold_page_dropped_by_cap"] = dropped
            out[arm]["dropped_by_cap_and_correct_only_from_gold_pages"] = dropped_gap
    if {"plain_pages", "plain_long"} <= set(vectors):
        out["pages_vs_length_control"] = paired(vectors["plain_long"], vectors["plain_pages"])
    return out


def print_summary(model: str, summary: Mapping[str, Any], numeric: int) -> None:
    """Print one model's accuracy, paired comparisons, and stages."""
    print(f"{model}:")
    for arm in ARMS:
        print(f"  {arm:12} {summary['arms'][arm]['correct']:2}/{numeric}  {summary['verdicts'][arm]}")
    for name, row in summary["paired"].items():
        print(
            f"  {name}: {row['difference']:+.4f} [{row['low']:+.4f}, {row['high']:+.4f}], "
            f"discordant {row['only_first']}/{row['only_second']}, McNemar p {row['mcnemar_p']:.3f}"
        )
    print(f"  stages {summary['stages']}")
    if "by_gold_pages" in summary:
        print(f"  by gold pages {summary['by_gold_pages']}")
    single = summary.get("single_run", {})
    if single:
        base = single["plain"]
        print(
            f"  single run, plain top 10: {base['correct']}/{numeric}, every gold page shown on "
            f"{base['all_gold_pages_shown']}, {base['mean_context_chars']:,} characters"
        )
    for arm in EXTRA_ARMS:
        if arm not in single:
            continue
        row = single[arm]
        print(f"  single run {arm}: {row['correct']}/{row['queries']}, {row['verdicts']}")
        print(
            f"    every gold page shown on {row['all_gold_pages_shown']} (correct on {row['correct_when_all_gold_shown']}), "
            f"{row['mean_items_shown']} items, {row['mean_context_chars']:,} characters, by gold pages {row['by_gold_pages']}"
        )
        for name in ("vs_plain", "gold_pages_vs_this"):
            r = row[name]
            print(f"    {name}: {r['difference']:+.4f} [{r['low']:+.4f}, {r['high']:+.4f}], p {r['mcnemar_p']:.3f}")
    if "pages_vs_length_control" in single:
        r = single["pages_vs_length_control"]
        print(
            f"  pages minus length control: {r['difference']:+.4f} [{r['low']:+.4f}, {r['high']:+.4f}], p {r['mcnemar_p']:.3f}"
        )
    if "prose_model_labels" in summary:
        prose = summary["prose_model_labels"]
        print(f"  prose ({prose['judge']}, model labels, {prose['queries']} queries): {prose['arms']}")
        for name in ("table_aware_vs_plain", "gold_pages_vs_table_aware"):
            r = prose[name]
            print(f"    {name}: {r['difference']:+.4f} [{r['low']:+.4f}, {r['high']:+.4f}], p {r['mcnemar_p']:.3f}")


def command_report(args: argparse.Namespace) -> int:
    """Score every cached model, compare the arms paired, and write the outputs."""
    queries = load_queries()
    root = args.root or default_root()
    numeric_ids = [q.query_id for q in queries if reference_quantity(q.answer) is not None]
    prose_ids = [q.query_id for q in queries if reference_quantity(q.answer) is None]
    retrieval = json.loads((HERE / "outputs" / "paired_retrieval.json").read_text())["per_query"]
    report: dict[str, Any] = {
        "produced_by": {
            "model": args.models[0],
            "readers": list(args.models),
            "judge": args.judge,
            "embeddings": EMBEDDER,
            "producer": "answer_numeric.py report",
            "note": "model is the first reader and readers lists them all; each reader's figures sit under "
            "models.<reader>, and the judge labels only the sentence references.",
        },
        "paired": True,
        "numeric_queries": len(numeric_ids),
        "tolerance": (
            "1% of the reference, or under half a unit in the reply's last written place, up to 5%, "
            "when the reply is no more precise than the reference; when the task states a rounding, "
            "under half a unit in the place it asks for, or 1% for a reply written at least that finely"
        ),
        "prompt_version": PROMPT_VERSION,
        "models": {},
    }
    records_dir = HERE / "outputs" / "records"
    records_dir.mkdir(parents=True, exist_ok=True)
    for model in args.models:
        arms, lines = score_model(model, queries, root, args.judge, retrieval)
        (records_dir / f"numeric-answers.{model}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        pages = {q.query_id: len(q.gold_pages) for q in queries}
        summary = summarise(arms, numeric_ids, prose_ids, retrieval, args.judge, gold_page_counts=pages)
        single = single_run_summary(model, queries, root, arms)
        if any(arm in single for arm in EXTRA_ARMS):
            summary["single_run"] = single
        report["models"][model] = summary
        print_summary(model, summary, len(numeric_ids))
    out = args.out or HERE / "outputs" / "numeric_answers.json"
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Answer on one model, or report every cached model."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="answer every question on one model")
    run.add_argument("--model", required=True, help="any model the proxy serves, such as claude-haiku-5-5")
    run.add_argument("--arms", nargs="+", choices=ARMS + EXTRA_ARMS, default=list(ARMS))
    run.add_argument("--per-minute", type=int, default=25)
    run.add_argument("--workers", type=int, default=4)
    run.add_argument("--judge", default=None, help=f"judge prose references with this model, such as {JUDGE_MODEL}")
    run.add_argument("--judge-per-minute", type=int, default=12)
    run.add_argument("--env-file", type=Path, default=None, help="a .env holding VECTOR_PROXY_API_KEY")
    run.add_argument(
        "--cap", type=float, default=None, help="stop before calling when the estimate exceeds this many dollars"
    )
    report = sub.add_parser("report", help="score and compare cached answers")
    report.add_argument("--models", nargs="+", required=True)
    report.add_argument("--out", type=Path, default=None)
    report.add_argument("--judge", default=JUDGE_MODEL)
    for p in (run, report):
        p.add_argument("--root", type=Path, default=None)
    args = parser.parse_args(argv)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    return command_run(args) if args.command == "run" else command_report(args)


if __name__ == "__main__":
    sys.exit(main())
