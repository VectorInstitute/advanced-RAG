"""Extra scores for the twin, all computed from the per-turn records. No model calls.

Why no LLM judge here: ConvFinQA's gold answers are numbers (or yes/no), so
``is_correct`` already decides correctness exactly. A judge adds cost and noise
without adding information. What the plain accuracy hides is *where* a run
fails, so these scores split the failures apart:

* retrieval       hit@k, nDCG@5 for the gold page
* attribution     accuracy when the page was / was not shown to the model
* failure types   one label per turn (retrieval miss, scale slip, sign, ...)
* conversation    how errors spread over a scripted conversation
* abstention      precision / recall / F1 and selective accuracy
* grounding       whether the numbers in a program come from the pages
* speed           per-turn latency percentiles
* uncertainty     conversation-clustered bootstrap intervals
"""

from __future__ import annotations

import json
import math
import os
import random
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence

from .data import ABSTAIN, Page


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _share(items: Sequence, cond: Callable) -> float | None:
    return round(sum(1 for x in items if cond(x)) / len(items), 4) if items else None


def _percentile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo), 3)


def _by_conversation(records: Iterable) -> dict[str, list]:
    convs: dict[str, list] = defaultdict(list)
    for r in records:
        convs[r.conv_id].append(r)
    return {k: sorted(v, key=lambda r: r.turn) for k, v in convs.items()}


# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #
def hit_at(records: Sequence, k: int) -> float | None:
    """Share of turns whose gold page is within the top ``k`` retrieved pages."""
    return _share(records, lambda r: 0 < r.gold_page_rank <= k)


def ndcg_at(records: Sequence, k: int = 5) -> float | None:
    """nDCG@k with one relevant page per turn, so the ideal DCG is 1."""
    if not records:
        return None
    gain = sum(1 / math.log2(r.gold_page_rank + 1) for r in records if 0 < r.gold_page_rank <= k)
    return round(gain / len(records), 4)


# --------------------------------------------------------------------------- #
# Failure types
# --------------------------------------------------------------------------- #
def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(0.01 * abs(b), 0.0005)


def classify(record) -> str:
    """One label per answerable turn. Order matters: the first match wins.

    ``correct``         right under the lenient scorer and the strict one
    ``scale_slip``      right only under the lenient scorer (x100 or /100)
    ``false_abstain``   said "I don't know" although the answer exists
    ``retrieval_miss``  wrong, and the gold page was not shown to the model
    ``sign_error``      right magnitude, wrong sign
    ``wrong_value``     page was shown and the model still got it wrong
                        (reading the wrong cell, wrong formula, arithmetic)
    """
    if record.correct_strict:
        return "correct"
    if record.correct:
        return "scale_slip"
    if record.pred == ABSTAIN:
        return "false_abstain"
    if not record.in_prompt:
        return "retrieval_miss"
    if (
        isinstance(record.pred, float)
        and isinstance(record.gold, float)
        and _close(-record.pred, record.gold)
    ):
        return "sign_error"
    return "wrong_value"


FAILURE_LABELS = ("correct", "scale_slip", "false_abstain", "retrieval_miss", "sign_error", "wrong_value")


def failure_shares(records: Sequence) -> dict[str, float | None]:
    labels = [classify(r) for r in records]
    return {f"share_{name}": _share(labels, lambda x, n=name: x == n) for name in FAILURE_LABELS}


# --------------------------------------------------------------------------- #
# Conversation-level behaviour
# --------------------------------------------------------------------------- #
def conversation_scores(answerable: Sequence) -> dict[str, float | None]:
    """How errors spread through a conversation.

    The system sees its own earlier answers, so one early miss can poison the
    later turns. ``conversation_progress`` is the average share of a
    conversation answered correctly *before* the first error (1.0 means no
    error), a gentler number than all-or-nothing conversation accuracy.
    """
    convs = _by_conversation(answerable)
    after_error: list[bool] = []
    after_clean: list[bool] = []
    progress: list[float] = []
    for turns in convs.values():
        failed = False
        first_error = len(turns)
        for i, r in enumerate(turns):
            (after_error if failed else after_clean).append(r.correct)
            if not r.correct and not failed:
                failed, first_error = True, i
        progress.append(first_error / len(turns))
    by_position = {
        "acc_turn_1": _share([r for r in answerable if r.turn == 0], lambda r: r.correct),
        "acc_turn_2": _share([r for r in answerable if r.turn == 1], lambda r: r.correct),
        "acc_turn_3plus": _share([r for r in answerable if r.turn >= 2], lambda r: r.correct),
    }
    return {
        **by_position,
        "acc_after_earlier_error": _share(after_error, bool),
        "acc_after_clean_history": _share(after_clean, bool),
        "conversation_progress": round(sum(progress) / len(progress), 4) if progress else None,
    }


# --------------------------------------------------------------------------- #
# Attribution: retrieval or reasoning?
# --------------------------------------------------------------------------- #
def attribution(answerable: Sequence) -> dict[str, float | None]:
    shown = [r for r in answerable if r.in_prompt]
    missed = [r for r in answerable if not r.in_prompt]
    return {
        "acc_page_shown": _share(shown, lambda r: r.correct),  # reasoning quality, retrieval held fixed
        "acc_page_missed": _share(missed, lambda r: r.correct),
    }


# --------------------------------------------------------------------------- #
# Abstention
# --------------------------------------------------------------------------- #
def abstention_scores(answerable: Sequence, nulls: Sequence) -> dict[str, float | None]:
    """Precision, recall and F1 of abstaining, plus selective accuracy.

    Positive class = "this turn has no answer". ``abstain_recall`` is the
    existing ``abstention_on_unanswerable``. ``selective_accuracy`` is accuracy
    over the turns the system chose to answer, and ``coverage`` is the share it
    chose to answer: together they place a run on the accuracy/coverage trade.
    """
    abstained_true = sum(1 for r in nulls if r.pred == ABSTAIN)
    abstained_false = sum(1 for r in answerable if r.pred == ABSTAIN)
    total_abstained = abstained_true + abstained_false
    precision = abstained_true / total_abstained if total_abstained else None
    recall = abstained_true / len(nulls) if nulls else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and (precision + recall)
        else None
    )
    answered = [r for r in answerable if r.pred != ABSTAIN]
    everything = list(answerable) + list(nulls)
    return {
        "abstain_precision": round(precision, 4) if precision is not None else None,
        "abstain_recall": round(recall, 4) if recall is not None else None,
        "abstain_f1": round(f1, 4) if f1 is not None else None,
        "selective_accuracy": _share(answered, lambda r: r.correct),
        "coverage": round(sum(1 for r in everything if r.pred != ABSTAIN) / len(everything), 4)
        if everything
        else None,
    }


# --------------------------------------------------------------------------- #
# Grounding of program-mode numbers
# --------------------------------------------------------------------------- #
_NUMBER = re.compile(r"\d[\d,]*\.?\d*|\.\d+")
#: Constants a program may use without copying them from a page.
_FREE_CONSTANTS = {0.0, 1.0, 100.0}


def _numbers(text: str) -> set[float]:
    found = set()
    for token in _NUMBER.findall(text):
        try:
            found.add(float(token.replace(",", "").rstrip(".")))
        except ValueError:
            continue
    return found


def _expression(raw_reply: str) -> str | None:
    match = re.search(r"\{.*\}", raw_reply, re.S)
    try:
        obj = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        return None
    value = obj.get("expression")
    return str(value) if value not in (None, "") else None


def grounding_scores(answerable: Sequence, pages: dict[str, Page] | None) -> dict[str, float | None]:
    """Whether every number in a program was copied from the pages or earlier answers.

    Only ``--answer program`` runs have an expression to check, so direct-mode
    runs return None. A literal counts as grounded if it appears on a page shown
    to the model, equals an earlier answer in the conversation (within 1%), or
    is 0, 1 or 100. ``ungrounded_number_rate`` is per literal;
    ``ungrounded_program_rate`` is per turn. High values mean the model invented
    or mis-copied inputs, which accuracy alone cannot tell apart from a bad formula.
    """
    if not pages:
        return {"ungrounded_number_rate": None, "ungrounded_program_rate": None}
    literals = ungrounded = programs = bad_programs = 0
    for turns in _by_conversation(answerable).values():
        earlier: list[float] = []
        for r in turns:
            expr = _expression(r.raw_reply)
            shown = set().union(*(_numbers(pages[p].full_text()) for p in r.pages_shown if p in pages)) if r.pages_shown else set()
            if expr is not None:
                nums = {n for n in _numbers(expr) if n not in _FREE_CONSTANTS}
                missing = {
                    n for n in nums if n not in shown and not any(_close(n, e) for e in earlier)
                }
                literals += len(nums)
                ungrounded += len(missing)
                programs += 1
                bad_programs += bool(missing)
            if isinstance(r.pred, float):
                earlier.append(r.pred)
    return {
        "ungrounded_number_rate": round(ungrounded / literals, 4) if literals else None,
        "ungrounded_program_rate": round(bad_programs / programs, 4) if programs else None,
    }


# --------------------------------------------------------------------------- #
# Speed
# --------------------------------------------------------------------------- #
def latency_scores(records: Sequence) -> dict[str, float | None]:
    values = [r.latency_s for r in records if getattr(r, "latency_s", 0.0) > 0]
    return {"latency_p50_s": _percentile(values, 0.5), "latency_p95_s": _percentile(values, 0.95)}


# --------------------------------------------------------------------------- #
# Uncertainty
# --------------------------------------------------------------------------- #
def cluster_bootstrap(
    records: Sequence,
    value: Callable[[object], float],
    *,
    samples: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
) -> tuple[float, float, float] | None:
    """Mean of ``value`` with a percentile interval, resampling whole conversations.

    Turns inside one conversation are not independent (a miss early spoils the
    rest), so resampling single turns would give an interval that is too tight.
    """
    convs = list(_by_conversation(records).values())
    if not convs:
        return None
    sums = [(sum(value(r) for r in turns), len(turns)) for turns in convs]
    rng = random.Random(seed)
    means = []
    for _ in range(samples):
        pick = [sums[rng.randrange(len(sums))] for _ in sums]
        total = sum(s for s, _ in pick)
        count = sum(n for _, n in pick)
        means.append(total / count)
    means.sort()
    lo = means[int((1 - confidence) / 2 * samples)]
    hi = means[min(samples - 1, int((1 + confidence) / 2 * samples))]
    point = sum(s for s, _ in sums) / sum(n for _, n in sums)
    return round(point, 4), round(lo, 4), round(hi, 4)


def paired_cluster_bootstrap(
    a: Sequence,
    b: Sequence,
    value: Callable[[object], float],
    *,
    samples: int = 5000,
    seed: int = 0,
    confidence: float = 0.95,
) -> tuple[float, float, float]:
    """Mean of (a - b) per turn, resampling conversations, for two runs over the same turns."""
    ca, cb = _by_conversation(a), _by_conversation(b)
    shared = sorted(set(ca) & set(cb))
    pairs = []
    for cid in shared:
        ta = {r.turn: r for r in ca[cid]}
        tb = {r.turn: r for r in cb[cid]}
        turns = sorted(set(ta) & set(tb))
        pairs.append((sum(value(ta[t]) - value(tb[t]) for t in turns), len(turns)))
    pairs = [p for p in pairs if p[1]]
    if not pairs:
        raise ValueError("the two runs share no turns")
    rng = random.Random(seed)
    means = []
    for _ in range(samples):
        pick = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        means.append(sum(s for s, _ in pick) / sum(n for _, n in pick))
    means.sort()
    point = sum(s for s, _ in pairs) / sum(n for _, n in pairs)
    return (
        round(point, 4),
        round(means[int((1 - confidence) / 2 * samples)], 4),
        round(means[min(samples - 1, int((1 + confidence) / 2 * samples))], 4),
    )


# Score groups. Each takes (answerable, nulls, pages) and returns flat key/value pairs.
# To add a score: write a function like these and decorate it with @score_group("name").
GROUPS: dict[str, Callable[[list, list, dict | None], dict]] = {}


def score_group(name: str):
    def register(fn):
        GROUPS[name] = fn
        return fn

    return register


@score_group("retrieval")
def _retrieval(ans, nul, pages):
    return {"hit_at_1": hit_at(ans, 1), "hit_at_3": hit_at(ans, 3), "hit_at_5": hit_at(ans, 5),
            "ndcg_at_5": ndcg_at(ans, 5)}


@score_group("attribution")
def _attribution(ans, nul, pages):
    return attribution(ans)


@score_group("failures")
def _failures(ans, nul, pages):
    return failure_shares(ans)


@score_group("conversation")
def _conversation(ans, nul, pages):
    return conversation_scores(ans)


@score_group("abstention")
def _abstention(ans, nul, pages):
    return abstention_scores(ans, nul)


@score_group("grounding")
def _grounding(ans, nul, pages):
    return grounding_scores(ans, pages)


@score_group("latency")
def _latency(ans, nul, pages):
    return latency_scores(ans + nul)


@score_group("interval")
def _interval(ans, nul, pages):
    ci = cluster_bootstrap(ans, lambda r: float(r.correct))
    return {"turn_accuracy_ci_low": ci[1], "turn_accuracy_ci_high": ci[2]} if ci else {}


def enabled_groups(env: dict | None = None) -> list[str]:
    """Groups switched on by TWIN_SCORES (all | none | a,b,c) minus TWIN_SCORES_SKIP (a,b)."""
    env = os.environ if env is None else env
    want = [g.strip() for g in env.get("TWIN_SCORES", "all").split(",") if g.strip()]
    skip = {g.strip() for g in env.get("TWIN_SCORES_SKIP", "").split(",") if g.strip()}
    names = list(GROUPS) if "all" in want or not want else [] if want == ["none"] else want
    unknown = [g for g in [*names, *skip] if g not in GROUPS]
    if unknown:
        raise ValueError(f"unknown score group(s) {unknown}; choose from {list(GROUPS)}")
    return [g for g in names if g not in skip]


def extra_scores(records: Sequence, pages: dict[str, Page] | None = None,
                 groups: Sequence[str] | None = None) -> dict[str, float | None]:
    """Scores from the enabled groups, as flat key/value pairs ready for results.csv."""
    answerable = [r for r in records if not r.is_null]
    nulls = [r for r in records if r.is_null]
    out: dict[str, float | None] = {}
    for name in enabled_groups() if groups is None else groups:
        out.update(GROUPS[name](answerable, nulls, pages))
    return out


__all__ = [
    "FAILURE_LABELS",
    "abstention_scores",
    "attribution",
    "classify",
    "cluster_bootstrap",
    "conversation_scores",
    "GROUPS",
    "enabled_groups",
    "extra_scores",
    "score_group",
    "failure_shares",
    "grounding_scores",
    "hit_at",
    "latency_scores",
    "ndcg_at",
    "paired_cluster_bootstrap",
]
