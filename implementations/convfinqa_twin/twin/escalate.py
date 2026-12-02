"""Escalation: when the cheap model's answer looks unreliable, ask a stronger model once.

The router uses signals that cost nothing (no extra model call):
* abstain  - the cheap model still abstains after its wider-page retry;
* ungrounded - an operand it cites is not a number on the pages shown, nor an earlier answer/operand.
Offline on saved runs these two flag 5-10% of turns with 0.7-0.8 precision (see SKILL.md).
"""

from __future__ import annotations

import re

from .contracts import Operand

_NUM = re.compile(r"\(?-?\$?\d[\d,]*\.?\d*\)?")


def numbers_in(text: str) -> set[float]:
    out: set[float] = set()
    for m in _NUM.findall(text):
        try:
            out.add(abs(float(m.strip("()$").replace(",", "").replace("$", ""))))
        except ValueError:
            pass
    return out


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(1e-9, 0.0005 * abs(b))


def is_grounded(value: float, pool: set[float]) -> bool:
    """On a page or earlier answer, allowing x100 or /100 (percent vs decimal)."""
    v = abs(value)
    return any(_close(v, x) or _close(v * 100, x) or _close(v / 100, x) for x in pool)


def ungrounded(operands: list[Operand], page_texts: list[str], prior_values: set[float]) -> bool:
    pool = set(prior_values)
    for text in page_texts:
        pool |= numbers_in(text)
    return any(o.value is not None and not is_grounded(o.value, pool) for o in operands)


def should_escalate(pred_is_abstain: bool, operands: list[Operand], page_texts: list[str], prior_values: set[float]) -> bool:
    return pred_is_abstain or ungrounded(operands, page_texts, prior_values)


def escalation_prompt(base_prompt: str, draft: str | None) -> str:
    """Same prompt, plus the cheap model's first attempt shown as possibly wrong."""
    if draft is None:
        return f"{base_prompt}\n\nA first attempt could not answer from the pages. Look again carefully."
    return (f"{base_prompt}\n\nFIRST ATTEMPT (may be wrong, check every operand against the pages):\n{draft}")
