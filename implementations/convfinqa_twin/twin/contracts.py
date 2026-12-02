"""Typed contracts for the answer step (pydantic), so the model's reply and the prior turns are fields, not free text.

* ``Operand``      one number the answer uses: the line item, its year, its value.
* ``ProgramReply`` what the model returns in program mode: operands first (it must say which line each number
                   comes from), then the expression Python evaluates.
* ``PriorTurn``    an earlier turn as the next prompt sees it: question, answer and the operands that answer used,
                   so "that total" has an explicit anchor instead of being re-guessed from prose.
"""

from __future__ import annotations

import json
import re

from pydantic import BaseModel, Field, ValidationError, field_validator


class Operand(BaseModel):
    item: str = Field(description="the line item, in a few words")
    year: str | None = Field(default=None, description="the year or period, if the table has one")
    value: float | None = Field(default=None, description="the number as printed on the page")

    def render(self) -> str:
        year = f" ({self.year})" if self.year else ""
        value = f" = {self.value:g}" if self.value is not None else ""
        return f"{self.item}{year}{value}"


OPERATIONS = ("lookup", "difference", "ratio", "percent_change", "sum")


class ProgramReply(BaseModel):
    operation: str = Field(default="", description="lookup | difference | ratio | percent_change | sum")
    operands: list[Operand] = Field(default_factory=list, description="every number the expression uses")
    expression: str = ""
    abstain: bool = False

    @field_validator("operation", mode="before")
    @classmethod
    def _op(cls, v):
        return "" if v is None else str(v).strip().lower()

    @field_validator("expression", mode="before")
    @classmethod
    def _text(cls, v):  # the model sometimes returns a bare number
        return "" if v is None else str(v)


class DirectReply(BaseModel):
    answer: float | str | None = None
    abstain: bool = False


class PriorTurn(BaseModel):
    question: str
    answer: str
    operands: list[Operand] = Field(default_factory=list)
    expression: str = ""  # shown only when the run carries expressions forward (--carry expr)

    def render(self) -> str:
        used = "; ".join(o.render() for o in self.operands)
        computed = f"\n(computed: {self.expression})" if self.expression else ""
        return f"Q: {self.question}\nA: {self.answer}" + (f"\n(used: {used})" if used else "") + computed


# Placeholders, not a worked sum: a concrete example such as (100 - 80) / 80 made the model copy its shape
# (a percent change) onto plain "change" questions (v4 run: 0.735 vs 0.786).
REPLY_EXAMPLE = ProgramReply(
    operation="<one of: lookup, difference, ratio, percent_change, sum>",
    operands=[Operand(item="<line item>", year="<year>", value=0.0)],
    expression="<arithmetic on the operand values>",
)


def parse_reply(raw: str, program: bool) -> ProgramReply | DirectReply | None:
    """The first JSON object in the reply, validated; None when it is missing or does not fit the contract."""
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        return None
    try:
        return (ProgramReply if program else DirectReply).model_validate_json(match.group(0))
    except (ValidationError, json.JSONDecodeError):
        return None


def operation_mismatch(reply: ProgramReply) -> bool:
    """True when the named operation and the expression disagree (e.g. "difference" but the expression divides)."""
    e, op = reply.expression, reply.operation
    divides = "/" in e
    if op in {"difference", "sum", "lookup"}:
        return divides
    if op in {"ratio", "percent_change"}:
        return not divides
    return False
