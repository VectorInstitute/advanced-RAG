"""Why a turn went wrong: one cause label and a plain-English reason, computed for free from what the run already has.

No model call. It compares the reply with the gold answer and the gold page, so it only runs where the gold is known
(the replay and the evaluation traces), never in a live answer path. Causes, checked in this order:

  correct                 nothing to explain
  cascade                 an earlier turn in this conversation was already wrong, so this one built on a bad answer
  retrieval_miss          the gold page was not in the prompt
  abstained               the page was there but the model said it could not answer
  sign_flipped            right size, wrong sign (a decrease or a loss printed in brackets)
  ratio_inverted          asked A in relation to B, answered B / A (or the reverse)
  wrong_page              an operand came from another page in the prompt, not the gold page
  operand_not_on_page     an operand is on no page: misread, mistyped, or carried from the wrong earlier answer
  wrong_cell_or_operation the numbers are on the gold page but the cell or the operation is not the gold one
"""

from __future__ import annotations

from .data import ABSTAIN
from .escalate import is_grounded, numbers_in


def _near(a: float, b: float) -> bool:
    return abs(a - b) <= max(0.01 * abs(b), 5e-4)


def _shape(pred, gold) -> str:
    """How a wrong number relates to the gold one: sign | inverse | other."""
    if isinstance(pred, str) or isinstance(gold, str):
        return "other"
    if gold != 0 and _near(-pred, gold):
        return "sign"
    if pred != 0 and gold != 0 and _near(1 / pred, gold):
        return "inverse"
    return "other"


def diagnose(*, correct: bool, pred, gold, in_prompt: bool, operands, gold_page_text: str,
             other_page_texts: list[str], earlier_wrong: bool) -> tuple[str, str]:
    """Return (cause, reason). operands are the Operand objects the reply named."""
    if correct:
        return "correct", ""
    if earlier_wrong:
        return "cascade", "an earlier turn in this conversation was already wrong, so this answer builds on it"
    if not in_prompt:
        return "retrieval_miss", "the gold page was not among the pages shown to the model"
    if pred == ABSTAIN:
        return "abstained", "the gold page was shown but the model said it could not answer"
    shape = _shape(pred, gold)
    if shape == "sign":
        return "sign_flipped", f"magnitude is right but the sign is reversed (answered {pred:g}, gold {gold:g})"
    if shape == "inverse":
        return "ratio_inverted", f"numerator and denominator are swapped (answered {pred:g}, gold {gold:g})"
    values = [abs(o.value) for o in operands if o.value is not None]
    on_gold = numbers_in(gold_page_text)
    elsewhere = set().union(*(numbers_in(t) for t in other_page_texts)) if other_page_texts else set()
    stray = [v for v in values if not is_grounded(v, on_gold)]
    if any(is_grounded(v, elsewhere) for v in stray):
        return "wrong_page", "an operand was read from a different page in the prompt, not the gold page"
    if stray:
        return "operand_not_on_page", "an operand does not appear on any page shown: misread, mistyped, or carried wrongly"
    return "wrong_cell_or_operation", "every operand is on the gold page, so the model picked a different cell, row, year or operation than the gold one"
