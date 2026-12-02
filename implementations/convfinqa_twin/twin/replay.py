"""The digital twin loop: replay each scripted conversation, turn by turn, and score it.

For every turn:
  1. build the search query      (raw | history | rewrite)
  2. find pages                  (Searcher, scoped to the company)
  3. answer from the top pages   (direct | program)
  4. score against the gold answer

The system sees its OWN earlier answers, not the gold ones, the way a real
chat works. So one early mistake can spoil the rest of the conversation, and
conversation accuracy shows that.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

from .answer import ANSWER_SYSTEM, system_prompt, REWRITE_SYSTEM, VERIFY_SYSTEM, answer_prompt, verify_prompt, is_correct, parse_reply_value, rewrite_prompt
from .contracts import ProgramReply, parse_reply
from .context import PageMemory, build_query
from .data import ABSTAIN, Conversation, Page
from .diagnose import diagnose
from .escalate import escalation_prompt, numbers_in, should_escalate
from .metrics import extra_scores
from .retrieval import SearchConfig, Searcher
from .tracing import Tracer


@dataclass
class TwinConfig:
    query: str = "rewrite"  # raw | history | recent | focus | rewrite
    memory: str = "none"  # none | pages (carry the conversation's best pages forward)
    memory_weight: float = 0.5
    answer: str = "program"  # direct | program
    scope: str = "company"  # company | global
    pages_in_prompt: int = 3
    carry: str = "operands"  # operands | expr (also show each earlier turn's computed expression)
    page_rule: str = ""  # "" | first: tell the model how to choose between filing years
    verify: bool = False  # program mode: a second call re-checks each operand against the page
    escalate_llm: object = None  # a stronger model; when set, turns the router flags are re-answered by it
    escalate_pages: int = 6
    abstain_retry_pages: int = 0  # >0: when the model abstains, ask once more with this many pages (0 = off)
    search: SearchConfig = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.search is None:
            self.search = SearchConfig()


@dataclass
class TurnRecord:
    conv_id: str
    turn: int
    question: str
    search_query: str
    gold_page: str
    gold_page_rank: int  # 1-based rank among retrieved pages, 0 = not retrieved
    in_prompt: bool  # was the gold page among the pages pasted into the prompt?
    pred: float | str
    gold: float | str
    correct: bool
    correct_strict: bool
    is_null: bool
    raw_reply: str
    pages_shown: tuple[str, ...] = ()  # page ids pasted into the prompt, best first
    latency_s: float = 0.0  # wall time for this turn (rewrite + search + answer)
    escalated: bool = False  # re-answered by the stronger model
    draft_pred: float | str = ""  # the cheap model's answer before escalation (when escalated)
    cause: str = ""  # why the turn was wrong (see diagnose.py); "correct" when it was right
    reason: str = ""  # the same, in a sentence


def _fmt(value: float | str) -> str:
    if isinstance(value, float):
        return f"{value:.5g}"
    return "I don't know" if value == ABSTAIN else str(value)


def _expression(raw: str) -> str:
    parsed = parse_reply(raw, True)
    return parsed.expression if isinstance(parsed, ProgramReply) else ""


def run_conversation(conv: Conversation, pages: dict[str, Page], searcher: Searcher, llm, cfg: TwinConfig,
                     tracer: Tracer | None = None) -> list[TurnRecord]:
    tracer = tracer or Tracer("off", {}, on=False)
    history: list[tuple[str, str]] = []
    used: list = []  # operands each earlier answer named, shown to the next turn
    prior: set[float] = set()  # numbers named by earlier answers, so a carried value counts as grounded
    wrong_before = False  # an earlier turn of this conversation was wrong
    exprs: list[str] = []  # expression each earlier answer computed (shown only with carry=expr)
    records = []
    memory = PageMemory(cfg.memory, weight=cfg.memory_weight)
    scope_key = conv.company if cfg.scope == "company" else "ALL"
    for t, turn in enumerate(conv.turns):
        started = time.perf_counter()
        with tracer.turn(conv.conv_id, t, turn.question, conv.is_null) as span:
            # 1. search query
            if cfg.query != "rewrite":
                query = build_query(cfg.query, [q for q, _ in history], turn.question)
            elif history:
                query = llm(REWRITE_SYSTEM, rewrite_prompt(history, turn.question), name="rewrite").strip()
            else:
                query = turn.question
            # 2. retrieve
            with tracer.step("search", as_type="retriever", input={"query": query, "scope": scope_key}) as step:
                found = searcher.page_ranking(query, scope_key, cfg.search, pages=max(10, cfg.pages_in_prompt))
                found = memory.blend(found)
                rank = found.index(conv.page_id) + 1 if conv.page_id in found else 0
                if step is not None:
                    step.update(output={"pages": found}, metadata={"gold_page": conv.page_id, "gold_page_rank": rank})
            # 3. answer
            context = [pages[p].full_text() for p in found[: cfg.pages_in_prompt]]
            base = answer_prompt(context, history, turn.question, used, exprs)
            reply = llm(system_prompt(cfg.answer, cfg.page_rule), base, name="answer")
            pred, operands = parse_reply_value(reply, cfg.answer)
            if pred == ABSTAIN and cfg.abstain_retry_pages > cfg.pages_in_prompt:
                wider = [pages[p].full_text() for p in found[: cfg.abstain_retry_pages]]
                base = answer_prompt(wider, history, turn.question, used, exprs)
                retry = llm(system_prompt(cfg.answer, cfg.page_rule), base, name="answer_retry")
                pred2, operands2 = parse_reply_value(retry, cfg.answer)
                if pred2 != ABSTAIN:
                    reply, pred, operands = retry, pred2, operands2
            if cfg.verify and cfg.answer == "program" and pred != ABSTAIN and operands:
                checked = llm(VERIFY_SYSTEM, verify_prompt(base, reply), name="verify")
                pred3, operands3 = parse_reply_value(checked, cfg.answer)
                if pred3 != ABSTAIN:
                    reply, pred, operands = checked, pred3, operands3
            # 3c. escalate: the router flags unreliable answers; the stronger model answers them instead
            escalated, draft_pred = False, ""
            if cfg.escalate_llm is not None and cfg.answer == "program":
                shown = [pages[p].full_text() for p in found[: cfg.pages_in_prompt]]
                if should_escalate(pred == ABSTAIN, operands, shown, prior):
                    wide = [pages[p].full_text() for p in found[: cfg.escalate_pages]]
                    big_base = answer_prompt(wide, history, turn.question, used, exprs)
                    draft = None if pred == ABSTAIN else reply
                    big = cfg.escalate_llm(ANSWER_SYSTEM[cfg.answer], escalation_prompt(big_base, draft), name="escalate")
                    pred_big, operands_big = parse_reply_value(big, cfg.answer)
                    escalated, draft_pred = True, pred
                    if pred_big != ABSTAIN or pred == ABSTAIN:
                        reply, pred, operands = big, pred_big, operands_big
            # 4. score
            record = TurnRecord(
                conv.conv_id, t, turn.question, query, conv.page_id, rank, 0 < rank <= cfg.pages_in_prompt, pred, turn.gold,
                is_correct(pred, turn.gold), is_correct(pred, turn.gold, lenient=False), conv.is_null, reply,
                tuple(found[: cfg.pages_in_prompt]), round(time.perf_counter() - started, 3), escalated, draft_pred,
            )
            if not conv.is_null:
                gold_text = pages[conv.page_id].full_text() if conv.page_id in pages else ""
                record.cause, record.reason = diagnose(
                    correct=record.correct, pred=pred, gold=turn.gold, in_prompt=record.in_prompt, operands=operands,
                    gold_page_text=gold_text,
                    other_page_texts=[pages[p].full_text() for p in found[: cfg.pages_in_prompt] if p != conv.page_id],
                    earlier_wrong=wrong_before)
            tracer.finish_turn(span, record)
        records.append(record)
        wrong_before = wrong_before or (not conv.is_null and not record.correct)
        history.append((turn.question, _fmt(pred)))
        used.append(operands)
        prior |= {abs(o.value) for o in operands if o.value is not None}
        if isinstance(pred, float):
            prior.add(abs(pred))
        exprs.append(_expression(reply) if cfg.carry == "expr" and pred != ABSTAIN else "")
    tracer.finish_conversation(conv.conv_id, records)
    return records


def run_all(conversations, pages, searcher, llm, cfg: TwinConfig, workers: int = 8,
            tracer: Tracer | None = None) -> list[TurnRecord]:
    with ThreadPoolExecutor(workers) as pool:
        batches = pool.map(lambda c: run_conversation(c, pages, searcher, llm, cfg, tracer), conversations)
        return [r for batch in batches for r in batch]


def summarise(records: list[TurnRecord], pages: dict[str, Page] | None = None) -> dict:
    ans = [r for r in records if not r.is_null]
    nul = [r for r in records if r.is_null]
    convs: dict[str, list[TurnRecord]] = {}
    for r in ans:
        convs.setdefault(r.conv_id, []).append(r)

    def share(xs, cond):
        return round(sum(1 for x in xs if cond(x)) / len(xs), 4) if xs else None

    return {
        "turns": len(ans),
        "conversations": len(convs),
        "retrieval_failure": share(ans, lambda r: not r.in_prompt),  # gold page not in the prompt
        "mrr": round(sum(1 / r.gold_page_rank for r in ans if r.gold_page_rank) / len(ans), 4) if ans else None,
        "turn_accuracy": share(ans, lambda r: r.correct),
        "turn_accuracy_strict": share(ans, lambda r: r.correct_strict),
        "conversation_accuracy": share(list(convs.values()), lambda rs: all(r.correct for r in rs)),
        "escalation_rate": share(ans, lambda r: r.escalated),
        "false_abstention": share(ans, lambda r: r.pred == ABSTAIN),
        "null_questions": len(nul),
        "abstention_on_unanswerable": share(nul, lambda r: r.pred == ABSTAIN),
        **{f"cause_{c}": share(ans, lambda r, c=c: r.cause == c) for c in sorted({r.cause for r in ans if r.cause and r.cause != "correct"})},
        **extra_scores(records, pages),
    }


def as_rows(records: list[TurnRecord]) -> list[dict]:
    return [asdict(r) for r in records]
