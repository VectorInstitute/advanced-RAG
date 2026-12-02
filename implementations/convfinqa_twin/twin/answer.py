"""Prompts, the calculator, and the scorer.

Two answer modes (one of our levers):
* ``direct``  - the model writes the final number itself (does the math in its head).
* ``program`` - the model writes an arithmetic expression; Python computes it.
"""

from __future__ import annotations

import ast
import json
import operator
import re

from .contracts import REPLY_EXAMPLE, DirectReply, Operand, PriorTurn, ProgramReply, parse_reply
from .data import ABSTAIN


# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #
REWRITE_SYSTEM = (
    "Rewrite the latest question in a conversation about a company's annual report "
    "into one standalone question. Fill in the metric, years and anything else the "
    "earlier turns imply. Return only the rewritten question."
)

# Prompt layout follows the PIR white paper (docs/PIR_v2.5.pdf): one statement per line, grouped by kind
# (role, rules, references, abstention, format), static text first, and the per-request payload last in the
# user message. A reference such as "that total" must come after its anchor (the earlier questions), so
# the program format makes the model name the anchor first ("refers_to") and only then write the expression.
_RULES = (
    "You answer questions about annual-report pages.\n"
    "\n"
    "Sources:\n"
    "- Use ONLY the pages given and the earlier answers in the conversation.\n"
    "\n"
    "Numbers:\n"
    "- Ratios and percentages are decimals: a 12.6% change is 0.126. Do not multiply by 100.\n"
    "- Keep the sign: a decrease is negative.\n"
    "- Yes/no questions: answer \"yes\" or \"no\".\n"
    "\n"
    "Operations (choose from the wording of the question):\n"
    "- \"change\", \"difference\", \"how much did it rise/fall/grow by\" -> difference: later minus earlier, in the "
    "same units. Do not divide.\n"
    "- \"percentage change\", \"growth rate\", \"% change\", \"rate of decline\" -> percent_change: "
    "(later - earlier) / earlier.\n"
    "- \"what percent of\", \"as a percentage of\", \"what share\", \"proportion\" -> ratio: part / whole.\n"
    "- \"what was\", \"how much was\" asking for one figure -> lookup: copy that figure.\n"
    "- \"total\", \"combined\", \"sum\" -> sum.\n"
    "- Add only the figures the question or the earlier answers name. Do not add every segment or every year on "
    "the page.\n"
    "- If the page prints a row labelled with the asked-for total, copy that row instead of adding parts.\n"
    "- Before copying a figure, read its column header and match the year to the question; columns may run "
    "newest-first or oldest-first.\n"
    "- A bare \"and in 2008?\" or \"what about X?\" repeats the operation of the previous question.\n"
    "\n"
    "References:\n"
    "- \"that total\", \"the total\", \"this change\", \"that amount\" point back to the line item the "
    "earlier questions just named.\n"
    "- Never swap in a different total from the page, even if it is labelled \"total\".\n"
    "\n"
    "Abstention:\n"
    "- If the pages do not contain what is needed, set \"abstain\": true. A wrong number is worse than no answer.\n"
    "- If you give an expression, \"abstain\" must be false.\n"
    "\n"
    "Format:\n"
)

ANSWER_SYSTEM = {
    "program": _RULES
    + "- Return JSON only, matching this example (keys in this order; list every number the expression uses as an "
    "operand, with the line item and year it comes from): "
    + REPLY_EXAMPLE.model_dump_json(exclude={"abstain"})[:-1] + ", \"abstain\": false}.\n"
    "- For a value read straight from a page, the expression is that number.",
    "direct": _RULES + "- Return JSON only: {\"answer\": <the final number>, \"abstain\": false}.",
}

# --page-rule first: several filings of one company are pasted together, best match first. Without a rule the model
# tends to read the newest one; the 70-failure analysis found this behind several wrong-page errors.
PAGE_RULE = (
    "\n\nPages:\n"
    "- Pages are listed best match first and may be different years of the same report.\n"
    "- If the question names a year, use the page for that report year. If it names none, use the first page that "
    "shows the line item, not the newest.\n"
    "- Take every number for one answer from the same page unless the question compares years across pages."
)


def system_prompt(mode: str, page_rule: str = "") -> str:
    return ANSWER_SYSTEM[mode] + (PAGE_RULE if page_rule == "first" and mode == "program" else "")


# Second pass (--verify): same rules, plus one block that tells the model to check its own draft against the page.
VERIFY_SYSTEM = (
    ANSWER_SYSTEM["program"]
    + "\n\nVerification:\n"
    "- You are given your draft reply. For each operand, find its row label and the column for its year on the page "
    "and confirm the value printed there.\n"
    "- If every operand is right, return the draft JSON unchanged.\n"
    "- If an operand is wrong, correct it and the expression, and return the corrected JSON.\n"
    "- Do not change the operation unless a corrected operand requires it."
)


def verify_prompt(base_prompt: str, draft: str) -> str:
    return f"{base_prompt}\n\nDRAFT REPLY:\n{draft}"


def rewrite_prompt(history: list[tuple[str, str]], question: str) -> str:
    convo = "\n".join(f"Q: {q}\nA: {a}" for q, a in history) or "(none)"
    return f"Conversation so far:\n{convo}\n\nLatest question: {question}"


def answer_prompt(pages_text: list[str], history: list[tuple[str, str]], question: str,
                  operands: list[list[Operand]] | None = None, expressions: list[str] | None = None) -> str:
    docs = "\n\n---\n\n".join(pages_text) or "(no pages found)"
    operands = operands or [[] for _ in history]
    expressions = expressions or ["" for _ in history]
    convo = "\n".join(PriorTurn(question=q, answer=a, operands=o, expression=x).render()
                      for (q, a), o, x in zip(history, operands, expressions)) or "(none)"
    return f"PAGES:\n{docs}\n\nCONVERSATION SO FAR:\n{convo}\n\nQUESTION: {question}"


# --------------------------------------------------------------------------- #
# Parsing + the calculator
# --------------------------------------------------------------------------- #
_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def tidy(x: float) -> float:
    """Round to 6 significant digits so answers read -0.0034459, not -0.0034458993797381117 (scoring tolerance is far wider)."""
    return float(f"{x:.6g}")


def calculate(expression: str) -> float:
    """Evaluate + - * / ( ) on numbers only, rounded with tidy(). Anything else raises ValueError."""
    clean = expression.replace(",", "").replace("$", "").replace("%", "").strip()

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = ev(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        raise ValueError(f"not allowed: {ast.dump(node)[:60]}")

    return tidy(ev(ast.parse(clean, mode="eval")))


def parse_reply_value(raw: str, mode: str) -> tuple[float | str, list[Operand]]:
    """Model reply -> (a number, "yes"/"no" or ABSTAIN, the operands it named). Unparseable counts as abstain."""
    reply = parse_reply(raw, mode == "program")
    if reply is None or reply.abstain:
        return ABSTAIN, []
    operands = reply.operands if isinstance(reply, ProgramReply) else []
    value = reply.expression if isinstance(reply, ProgramReply) else reply.answer
    if isinstance(value, (int, float)):
        return tidy(float(value)), operands
    text = str(value).strip().lower()
    if text in {"yes", "no"}:
        return text, operands
    try:
        return calculate(text), operands
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError):
        return ABSTAIN, operands


def parse_answer(raw: str, mode: str) -> float | str:
    return parse_reply_value(raw, mode)[0]


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def is_correct(pred: float | str, gold: float | str, lenient: bool = True) -> bool:
    """Within 1% of gold (and always allowing 0.0005, so 3-decimal rounding passes). Lenient also accepts x100 / /100."""
    if gold == ABSTAIN or pred == ABSTAIN:
        return pred == gold
    if isinstance(gold, str) or isinstance(pred, str):
        return str(pred).lower() == str(gold).lower()

    def close(a: float, b: float) -> bool:
        return abs(a - b) <= max(0.01 * abs(b), 0.0005)

    if close(pred, gold):
        return True
    return lenient and (close(pred / 100, gold) or close(pred * 100, gold))
