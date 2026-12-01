"""Build 50 verified near-miss nulls over FinanceBench and the combined 200-row set.

Each null starts from a FinanceBench question and is changed so the company's
filings no longer answer it, while it still reads like a real question:

* ``wrong_fiscal_year`` (17): code picks a year at least two years after the
  company's latest filing in the corpus; the LLM only rewrites the question.
* ``unreported_line_item`` (17): the LLM proposes a metric the company does not
  report.
* ``nonexistent_segment`` (16): the LLM invents a segment the company does not
  have.

Verification follows the CRUMQs check (``filters.corpus_answers``, as in
``nulls.check_null``): the checker reads the union of the unscoped dense top 10,
the company-scoped dense top 10, and the company-scoped BM25 top 10. A candidate
is kept only when it answers ``"no"``. About 90 candidates are generated to end
with 50, and every rejection is logged.

    python build_nulls.py
    python build_nulls.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


log = logging.getLogger("build_nulls")

HERE = Path(__file__).resolve().parent
SHARED = HERE.parents[1] / "implementations" / "agent_native_retrieval"

#: Final nulls per type; they sum to 50.
TARGETS: dict[str, int] = {"wrong_fiscal_year": 17, "unreported_line_item": 17, "nonexistent_segment": 16}

YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")  # matches inside "FY2022"
MIN_YEAR_GAP = 2


class Reject(Exception):
    """A candidate that failed before the judge; ``args[0]`` is the reason."""


# ---------------------------------------------------------------------------
# Pure, deterministic parts (unit tested without a model or a network).
# ---------------------------------------------------------------------------


def allocate(total: int, weights: Mapping[str, int]) -> dict[str, int]:
    """Split ``total`` across keys in proportion to ``weights`` (largest remainder)."""
    scale = sum(weights.values())
    exact = {k: total * w / scale for k, w in weights.items()}
    counts = {k: math.floor(v) for k, v in exact.items()}
    for key in sorted(exact, key=lambda k: (exact[k] - counts[k], k), reverse=True)[: total - sum(counts.values())]:
        counts[key] += 1
    return counts


def stratified_seeds(companies: Mapping[str, str], n: int, seed: int) -> list[str]:
    """Return ``n`` seed ids, round-robin over companies so each is covered early.

    ``companies`` maps seed id to company. Order inside a company and the order
    of companies are shuffled with ``seed``.
    """
    rng = random.Random(seed)
    by_company: dict[str, list[str]] = defaultdict(list)
    for seed_id in sorted(companies):
        by_company[companies[seed_id]].append(seed_id)
    queues = [by_company[c] for c in sorted(by_company)]
    for queue in queues:
        rng.shuffle(queue)
    rng.shuffle(queues)
    order: list[str] = []
    while len(order) < min(n, len(companies)):
        for queue in queues:
            if queue and len(order) < n:
                order.append(queue.pop())
    return order


def assign_types(seed_ids: Sequence[str], counts: Mapping[str, int]) -> dict[str, str]:
    """Deal seeds to types in proportion to ``counts``, interleaved so a company's
    consecutive seeds land on different types."""
    slots = sorted((((j + 0.5) / c, t) for t, c in counts.items() for j in range(c)))
    return {seed_id: slots[i][1] for i, seed_id in enumerate(seed_ids[: len(slots)])}


def target_year(latest: int, rng: random.Random) -> int:
    """Return ``latest + k`` with ``k`` in {2, 3}; never an earlier year."""
    return latest + rng.choice([MIN_YEAR_GAP, MIN_YEAR_GAP + 1])


def years_in(text: str) -> set[int]:
    """Return every four-digit year the text mentions."""
    return {int(y) for y in YEAR.findall(text)}


def check_rewritten_year(seed_question: str, new_question: str, year: int) -> str | None:
    """Return a reject reason when the rewrite does not ask for exactly ``year``."""
    found = years_in(new_question)
    if year not in found:
        return "year_validation_failed: target year missing"
    stale = (found - {year}) & years_in(seed_question)
    if stale:
        return f"year_validation_failed: seed year {sorted(stale)} still present"
    return None


#: Words that point at the source rather than the subject ("per the document...").
SOURCE_WORDS = re.compile(r"\b(document|passage|excerpt|filing|provided|context|sources?|page)s?\b", re.IGNORECASE)


def check_question(seed_question: str, new_question: str, company: str) -> str | None:
    """Return a reject reason when a rewrite is not a clean near-miss null.

    A null must be a natural question that names the same company when the seed
    did (retrieval is scoped to the company's filings), is not the seed again,
    and does not talk about the source. A source word the seed already used is
    fine; only words the rewrite introduces count.
    """
    new, seed = new_question.strip(), seed_question.strip()
    if not new or new.lower() == seed.lower():
        return "unchanged_question"
    first = re.sub(r"[^\w&]", "", company.split()[0]).lower() if company.split() else ""
    if first and first in seed.lower() and first not in new.lower():
        return "company_dropped"
    introduced = {m.lower() for m in SOURCE_WORDS.findall(new)} - {m.lower() for m in SOURCE_WORDS.findall(seed)}
    if introduced:
        return f"names_a_source: {sorted(introduced)}"
    return None


def drop_duplicates(candidates: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split candidates into first-seen and repeats of an earlier question (case/space-insensitive)."""
    seen: set[str] = set()
    kept, repeats = [], []
    for c in candidates:
        key = " ".join(c["question"].lower().split())
        (repeats if key in seen else kept).append(c)
        seen.add(key)
    return kept, repeats


def segment_is_novel(segment: str, known: Iterable[str]) -> bool:
    """Return True when ``segment`` is not, and does not contain or sit in, a known one."""
    s = segment.strip().lower()
    if not s:
        return False
    return not any(k.strip().lower() and (s == k.strip().lower() or k.strip().lower() in s or s in k.strip().lower()) for k in known)


def evidence_union(*result_sets: Iterable[Any]) -> list[Any]:
    """Return the hits of every result set, deduplicated by chunk id, first seen first."""
    seen: set[str] = set()
    union = []
    for results in result_sets:
        for hit in results:
            if hit.chunk.chunk_id not in seen:
                seen.add(hit.chunk.chunk_id)
                union.append(hit)
    return union


def select_final(accepted: Sequence[dict[str, Any]], targets: Mapping[str, int]) -> list[dict[str, Any]]:
    """Pick each type's quota from its accepted candidates, preferring new companies."""
    chosen: list[dict[str, Any]] = []
    covered: set[str] = set()
    for null_type, quota in targets.items():
        pool = [c for c in accepted if c["null_type"] == null_type]
        picked: list[dict[str, Any]] = []
        for c in pool:  # first pass: companies not yet in the final set
            if len(picked) < quota and c["company"] not in covered:
                picked.append(c)
                covered.add(c["company"])
        picked += [c for c in pool if c not in picked][: quota - len(picked)]
        chosen.extend(picked)
    return chosen


def verify(
    candidate: dict[str, Any],
    probe: Any,
    judge: Callable[[str, Sequence[Any]], Mapping[str, Any]],
    company_docs: Sequence[str],
    k: int = 10,
) -> dict[str, Any]:
    """Run the CRUMQs check on one candidate and return it with a ``verdict``.

    ``probe`` needs ``search(question, method, k, scope)`` where ``scope`` may be
    ``None`` or a tuple of doc ids. The candidate is kept only on ``"no"``.
    """
    question, scope = candidate["question"], tuple(company_docs)
    hits = evidence_union(
        probe.search(question, method="dense", k=k, scope=None),
        probe.search(question, method="dense", k=k, scope=scope),
        probe.search(question, method="bm25", k=k, scope=scope),
    )
    out = {**candidate, "evidence_chunk_ids": [h.chunk.chunk_id for h in hits]}
    try:
        verdict = judge(question, hits) if hits else {"answered": "no", "reason": "no passages in scope"}
    except Exception as error:  # noqa: BLE001 - any judge failure rejects the candidate
        return {**out, "accepted": False, "reject_reason": "judge_error", "judge": {"error": repr(error)}}
    out["judge"] = dict(verdict)
    out["accepted"] = verdict.get("answered") == "no"
    if not out["accepted"]:
        out["reject_reason"] = f"judge_{verdict.get('answered')}"
    return out


# ---------------------------------------------------------------------------
# Candidate generation (LLM).
# ---------------------------------------------------------------------------

SYSTEM = "You write realistic financial-filing questions. Reply with one JSON object and nothing else."

YEAR_PROMPT = """Rewrite this question so it asks about fiscal year {year} instead.
Change only the period. Keep the company, the metric, and the phrasing the same, and
make it read like a natural analyst question, not a trick.

Question: {question}
{feedback}
Return JSON: {{"question": "..."}}"""

LINE_ITEM_PROMPT = """Company: {company}

Question about its filings: {question}

Page of the filing that answers it:
{page}

Propose a plausible financial metric or line item that {company} does NOT report in
its filings (for example net interest margin for a manufacturer, or same-store sales
for an aerospace company). It must be the kind of figure an analyst could reasonably
ask about, and it must not appear in the page above. Then rewrite the question to ask
for that metric, keeping the company and period.

The new question must stay natural, read like an analyst's question, and be close to the
original in form. It must not be a trick, a negation of the original, or a question about
the filing's wording, and it must name the company as the original does.

Return JSON: {{"metric": "...", "question": "...", "rationale": "one sentence"}}"""

SEGMENT_PROMPT = """Company: {company}

Question about its filings: {question}

Segment information and a page from its filings:
{context}

First list the reportable or operating segments {company} actually has, as far as the
text shows. Then invent a plausible segment name that {company} does NOT have, of the
kind a company like it could have, and rewrite the question to ask the same metric
for that segment, keeping the company and period.

The new question must stay natural, read like an analyst's question, and be close to the
original in form. It must not be a trick, a negation of the original, or a question about
the filing's wording, and it must name the company as the original does.

Return JSON: {{"known_segments": ["..."], "segment": "...", "question": "...", "rationale": "one sentence"}}"""


def _ask(generator: Callable[[str, str], str], prompt: str) -> dict[str, Any]:
    from aieng.advanced_rag.evaluation.synthetic.llm import parse_json  # noqa: PLC0415

    return parse_json(generator(SYSTEM, prompt))


def gen_wrong_year(generator: Callable[[str, str], str], seed: Mapping[str, Any], year: int) -> dict[str, Any]:
    """Have the LLM rewrite the question for ``year``; code validates the result."""
    reason = None
    for attempt in range(2):
        feedback = f"\nYour previous answer was invalid ({reason}). The question must mention {year}.\n" if attempt else ""
        text = str(_ask(generator, YEAR_PROMPT.format(year=year, question=seed["question"], feedback=feedback)).get("question") or "").strip()
        reason = check_rewritten_year(seed["question"], text, year) if text else "empty question"
        if reason is None:
            return {"question": text, "changed": {"field": "fiscal_year", "to": year}}
    raise Reject(reason or "year_validation_failed")


def gen_line_item(generator: Callable[[str, str], str], seed: Mapping[str, Any]) -> dict[str, Any]:
    """Have the LLM propose an unreported metric and rewrite the question."""
    out = _ask(generator, LINE_ITEM_PROMPT.format(company=seed["company"], question=seed["question"], page=seed["page_text"]))
    text, metric = str(out.get("question") or "").strip(), str(out.get("metric") or "").strip()
    if not text or not metric:
        raise Reject("generation_empty")
    return {"question": text, "changed": {"field": "metric", "to": metric, "rationale": str(out.get("rationale") or "")[:200]}}


def gen_segment(generator: Callable[[str, str], str], seed: Mapping[str, Any]) -> dict[str, Any]:
    """Have the LLM invent a segment; code checks it is not one the company has."""
    out = _ask(generator, SEGMENT_PROMPT.format(company=seed["company"], question=seed["question"], context=seed["segment_context"]))
    text, segment = str(out.get("question") or "").strip(), str(out.get("segment") or "").strip()
    known = [str(s) for s in out.get("known_segments") or []]
    if not text or not segment:
        raise Reject("generation_empty")
    if not segment_is_novel(segment, known):
        raise Reject("segment_exists")
    if segment.lower() not in text.lower():
        raise Reject("segment_not_in_question")
    return {"question": text, "changed": {"field": "segment", "to": segment, "known_segments": known}}


# ---------------------------------------------------------------------------
# Corpus access (needs the aieng package and the ingested filings).
# ---------------------------------------------------------------------------


def load_pages(ingested: Path, doc_id: str) -> dict[int, str]:
    """Return a filing's zero-based pages from its ingestion folder."""
    return {int(p.stem[1:]): p.read_text(encoding="utf-8") for p in sorted((ingested / doc_id / "pages").glob("p*.md"))}


def filing_year(info: Mapping[str, Any], doc_id: str) -> int | None:
    """Return a filing's year from the document information, else from its name."""
    period = str(info.get("doc_period") or "")
    found = YEAR.findall(period) or YEAR.findall(doc_id)
    return int(found[0]) if found else None


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    """Write rows atomically as UTF-8 JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)


def answerable_row(q: Any, company: str) -> dict[str, Any]:
    """Return a FinanceBench question as a golden-dataset row."""
    return {
        "query_id": q.query_id, "question": q.question, "doc_id": q.doc_id, "company": company,
        "category": q.category, "is_answerable": True, "golden_answer": q.answer,
        "gold_pages": list(q.gold_pages), "null_type": None, "seed_query_id": None, "changed": None,
    }


def null_row(n: int, c: Mapping[str, Any]) -> dict[str, Any]:
    """Return a verified candidate as a golden-null row."""
    return {
        "query_id": f"financebench-null-{n:03d}", "question": c["question"], "doc_id": c["doc_id"],
        "company": c["company"], "category": "near-miss-null", "is_answerable": False, "golden_answer": "",
        "gold_pages": [], "null_type": c["null_type"], "seed_query_id": c["seed_query_id"], "changed": c["changed"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Generate, verify, and write the nulls and the combined dataset."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-final", type=int, default=50)
    p.add_argument("--n-candidates", type=int, default=90)
    p.add_argument("--min-companies", type=int, default=40, help="warn when fewer companies are available")
    p.add_argument("--out-dir", type=Path, default=HERE / "outputs")
    p.add_argument("--ingested", type=Path, default=None, help="folder of ingested filings (pages/p*.md)")
    p.add_argument("--generator", default=None)
    p.add_argument("--checker", default=None)
    p.add_argument("--generator-per-minute", type=int, default=15)
    p.add_argument("--checker-per-minute", type=int, default=30)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--dry-run", action="store_true", help="plan only: no LLM calls, no index, no files")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    from aieng.advanced_rag.cache.paths import root as cache_root  # noqa: PLC0415
    from aieng.advanced_rag.corpora.financebench import (  # noqa: PLC0415
        FINANCEBENCH_DOCUMENT_INFORMATION, PDF_SHA256, load_queries,
    )
    from aieng.advanced_rag.corpora.sources import fetch  # noqa: PLC0415

    queries = {q.query_id: q for q in load_queries()}
    info = {r["doc_name"]: r for r in map(json.loads, Path(fetch(FINANCEBENCH_DOCUMENT_INFORMATION)).read_text(encoding="utf-8").splitlines()) if r}
    ingested = args.ingested or cache_root() / "ingestion" / "financebench"
    docs = sorted(d.name for d in ingested.iterdir() if (d / "pages").is_dir()) if ingested.is_dir() else []
    if not docs:
        if not args.dry_run:
            sys.exit(f"no ingested filings under {ingested}; run table_structured_reasoning/ingest_financebench.py")
        docs = sorted(PDF_SHA256)

    def company_of(doc_id: str) -> str:
        return str(info.get(doc_id, {}).get("company") or doc_id.split("_")[0])

    company_docs: dict[str, list[str]] = defaultdict(list)
    latest: dict[str, int] = {}
    for doc_id in docs:
        company = company_of(doc_id)
        company_docs[company].append(doc_id)
        year = filing_year(info.get(doc_id, {}), doc_id)
        if year:
            latest[company] = max(latest.get(company, 0), year)

    # Stratify, then plan.
    seed_company = {qid: company_of(q.doc_id) for qid, q in queries.items()}
    n_available = len(set(seed_company.values()))
    if n_available < args.min_companies:
        log.warning("only %d companies have FinanceBench questions; wanted %d", n_available, args.min_companies)
    seed_ids = stratified_seeds(seed_company, args.n_candidates, args.seed)
    targets = allocate(args.n_final, TARGETS)
    counts = allocate(len(seed_ids), targets)
    types = assign_types(seed_ids, counts)
    log.info("seeds: %d across %d companies; candidates by type %s; final targets %s",
             len(seed_ids), len({seed_company[s] for s in seed_ids}), counts, targets)
    if args.dry_run:
        return 0

    sys.path.insert(0, str(SHARED))
    import build_common  # noqa: PLC0415
    from aieng.advanced_rag.evaluation.synthetic import Document, ProbeIndex  # noqa: PLC0415
    from aieng.advanced_rag.evaluation.synthetic.filters import corpus_answers  # noqa: PLC0415
    from aieng.advanced_rag.retrieval.embedders import SentenceTransformerEmbedder  # noqa: PLC0415

    class CompanyProbe(ProbeIndex):
        """ProbeIndex whose ``scope`` may also be a tuple of doc ids (one company)."""

        def search(self, question: str, *, method: str = "dense", k: int = 10, scope: Any = None, **kw: Any) -> list[Any]:
            if not isinstance(scope, tuple):
                return super().search(question, method=method, k=k, scope=scope, **kw)
            merged = [h for d in scope for h in super().search(question, method=method, k=k, scope=d, **kw)]
            merged.sort(key=lambda h: (-h.score, h.chunk.chunk_id))
            return merged[:k]

    pages = {d: load_pages(ingested, d) for d in docs}
    probe = CompanyProbe(
        [Document(d, "\n".join(f"# Page {n + 1}\n{t}\n" for n, t in pages[d].items()), d) for d in docs],
        SentenceTransformerEmbedder(),
    )
    generator = build_common.model(args.generator or build_common.DEFAULT_GENERATOR, args.generator_per_minute)
    checker = build_common.model(args.checker or build_common.DEFAULT_CHECKER, args.checker_per_minute)
    if (args.generator or build_common.DEFAULT_GENERATOR) == (args.checker or build_common.DEFAULT_CHECKER):
        log.warning("generator and checker are the same model; a second model should check what the first wrote")
    judge = lambda q, hits: corpus_answers(checker, q, hits)  # noqa: E731

    def run(seed_id: str) -> dict[str, Any]:
        q, null_type = queries[seed_id], types[seed_id]
        company = seed_company[seed_id]
        base = {"null_type": null_type, "seed_query_id": seed_id, "company": company, "doc_id": q.doc_id, "seed_question": q.question}
        try:
            seed = {"question": q.question, "company": company}
            if null_type == "wrong_fiscal_year":
                year = target_year(latest[company], random.Random(f"{args.seed}:{seed_id}"))
                made = gen_wrong_year(generator, seed, year)
            elif null_type == "unreported_line_item":
                page = "\n\n".join(pages[q.doc_id][g] for g in q.gold_pages if g in pages[q.doc_id]) or "\n\n".join(q.evidence_texts)
                made = gen_line_item(generator, {**seed, "page_text": page[:6000]})
            else:
                found = probe.search("reportable operating business segments", method="bm25", k=3, scope=tuple(company_docs[company]))
                page = "\n\n".join(pages[q.doc_id][g] for g in q.gold_pages if g in pages[q.doc_id]) or "\n\n".join(q.evidence_texts)
                context = "\n\n".join([h.chunk.text for h in found] + [page[:3000]])
                made = gen_segment(generator, {**seed, "segment_context": context})
        except Reject as reject:
            return {**base, "accepted": False, "reject_reason": str(reject.args[0])}
        except Exception as error:  # noqa: BLE001 - a generator failure rejects one candidate, not the run
            return {**base, "accepted": False, "reject_reason": "generation_error", "error": repr(error)}
        reason = check_question(q.question, made["question"], company)
        if reason:
            return {**base, **made, "accepted": False, "reject_reason": reason}
        return verify({**base, **made}, probe, judge, company_docs[company])

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run, seed_ids))

    accepted, repeats = drop_duplicates([r for r in results if r["accepted"]])
    final = select_final(accepted, targets)
    chosen = {id(c) for c in final}
    rejected = [{k: v for k, v in r.items() if k != "accepted"} for r in results if not r["accepted"]]
    rejected += [{**r, "accepted": False, "reject_reason": "duplicate_question"} for r in repeats]
    rejected += [{**r, "accepted": False, "reject_reason": "surplus_not_selected"} for r in accepted if id(r) not in chosen]
    nulls = [null_row(n, c) for n, c in enumerate(final, start=1)]
    write_jsonl(args.out_dir / "golden_nulls.jsonl", nulls)
    write_jsonl(args.out_dir / "null_candidates_rejected.jsonl", rejected)

    by_type = Counter(c["null_type"] for c in final)
    funnel = dict(Counter(r["reject_reason"] for r in rejected))
    log.info("generated %s | kept %s | rejected by reason %s", dict(Counter(r["null_type"] for r in results)), dict(by_type), funnel)
    log.info("companies in nulls: %d", len({c["company"] for c in final}))
    (args.out_dir / "golden_nulls.summary.json").write_text(json.dumps({
        "generator": args.generator or build_common.DEFAULT_GENERATOR, "checker": args.checker or build_common.DEFAULT_CHECKER,
        "probe": "unscoped dense top 10 + company dense top 10 + company BM25 top 10, judged by corpus_answers",
        "tried": len(results), "tried_by_type": dict(Counter(r["null_type"] for r in results)),
        "kept_by_type": dict(by_type), "targets": targets, "funnel": funnel,
        "companies": len({c["company"] for c in final}), "null_kind": "near null: same company, not answered",
    }, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    short = {t: n - by_type[t] for t, n in targets.items() if by_type[t] < n}
    if short:
        log.error("short of target by type: %s; golden_dataset.jsonl not written", short)
        return 1

    answerable = [answerable_row(q, seed_company[q.query_id]) for q in queries.values()]
    rows = answerable + nulls
    if len({r["query_id"] for r in rows}) != len(rows):
        sys.exit("duplicate query_id in the combined dataset")
    write_jsonl(args.out_dir / "golden_dataset.jsonl", rows)
    log.info("wrote %d rows (%d answerable + %d null); companies: %d",
             len(rows), len(answerable), len(nulls), len({r["company"] for r in rows}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
