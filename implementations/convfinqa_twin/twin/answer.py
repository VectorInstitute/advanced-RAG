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

from .data import ABSTAIN


# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #
REWRITE_SYSTEM = (
    "Rewrite the latest question in a conversation about a company's annual report "
    "into one standalone question. Fill in the metric, years and anything else the "
    "earlier turns imply. Return only the rewritten question."
)

_RULES = (
    "You answer questions about annual-report pages. Use ONLY the pages given and the "
    "earlier answers in the conversation.\n"
    "- Ratios and percentages are decimals: a 12.6% change is 0.126. Do not multiply by 100.\n"
    "- Keep the sign: a decrease is negative.\n"
    "- Yes/no questions: answer \"yes\" or \"no\".\n"
    "- If the pages do not contain what is needed, set \"abstain\": true. A wrong number is "
    "worse than no answer.\n"
)

ANSWER_SYSTEM = {
    "program": _RULES
    + "Return JSON only: {\"expression\": \"<arithmetic using numbers copied from the pages "
    "or earlier answers, with + - * / ( ) only>\", \"abstain\": false}. For a value read "
    "straight from a page, the expression is that number.",
    "direct": _RULES + "Return JSON only: {\"answer\": <the final number>, \"abstain\": false}.",
}


def rewrite_prompt(history: list[tuple[str, str]], question: str) -> str:
    convo = "\n".join(f"Q: {q}\nA: {a}" for q, a in history) or "(none)"
    return f"Conversation so far:\n{convo}\n\nLatest question: {question}"


def answer_prompt(pages_text: list[str], history: list[tuple[str, str]], question: str) -> str:
    docs = "\n\n---\n\n".join(pages_text) or "(no pages found)"
    convo = "\n".join(f"Q: {q}\nA: {a}" for q, a in history) or "(none)"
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


def calculate(expression: str) -> float:
    """Evaluate + - * / ( ) on numbers only. Anything else raises ValueError."""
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

    return ev(ast.parse(clean, mode="eval"))


def parse_answer(raw: str, mode: str) -> float | str:
    """Model reply -> a number, "yes"/"no", or ABSTAIN. Unparseable counts as abstain."""
    match = re.search(r"\{.*\}", raw, re.S)
    try:
        obj = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        obj = {}
    if not obj or obj.get("abstain"):
        return ABSTAIN
    value = obj.get("expression" if mode == "program" else "answer")
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().lower()
    if text in {"yes", "no"}:
        return text
    try:
        return calculate(text)
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError):
        return ABSTAIN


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
