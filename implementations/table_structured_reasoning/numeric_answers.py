r"""Parse numbers out of financial answers and check them against a reference value.

A reader's answer to "What were Instruments net revenues (in USD millions)?"
can be ``$4,812 million``, ``$4.812 billion``, or ``4812``, and all of them
state a reference of ``$4812.00``. This module reads the quantity a reply
states and decides whether it matches, under rules stated here so that a
reader of the results can check them. Every figure in this docstring is
invented.

Reading a quantity
------------------
- Thousands separators are removed: ``4,812`` is 4812.
- A scale word or suffix multiplies the value: ``thousand``, ``million``,
  ``billion``, ``trillion``, and the short forms ``k``, ``mn``, ``mm``, ``bn``,
  ``tn``. A single letter attached to the digits (``6.5B``, ``4,812M``) is a
  scale after a currency sign or on a number with a comma or a decimal point,
  so the name ``3M`` is not three million.
- A percent sign, ``percent``, or ``pct`` marks a percentage, and basis points
  become one: 30 bps is 0.3%. A trailing ``x`` or ``times`` is dropped.
- A minus sign or accounting parentheses make the value negative. A hyphen
  right after a letter or digit is a range or a compound, never a sign.
- A four-digit integer from 1900 to 2099 with no currency, scale, or percent
  is a year when a word such as ``in``, ``FY``, or ``fiscal`` precedes it, or a
  word or a colon follows it, or a date such as "June 30," precedes it. A day
  of the month before a year is skipped, as are numbers fused to letters
  (``FY2022``, ``Q2``, ``10-K``).

Choosing the quantity
---------------------
The scored text is the reply's last ``ANSWER:`` line, or the line after it,
less a leading bullet, when the marker stands alone. A reply with no marker is
scored on its last ``\boxed{}`` answer, or else on its last line that holds a
number. Within that text, quantities outside parentheses are preferred, and a
quantity in its own accounting parentheses, as in ``(4,812)``, counts as
outside them. Of those, the quantities after the last ``=`` outside
parentheses are preferred, and of them the first that carries a currency, a
scale, or a percent, or else the first. Two quantities joined by a hyphen, a
dash, ``to``, ``and``, or ``or``, with at most a year between ("$6,812 million
in 2031 and $7,341 million in 2032"), are two bounds or two alternatives,
scored ``range``. After "from", the second of two such quantities is the
answer: "decreased from 12.9% to (0.4)%" states (0.4)%.

Matching a reference
--------------------
- The question's unit ("in USD millions", "USD (billions)") applies to a
  number with no scale of its own, and a bare number may also be written in
  full. With no unit in the question, a bare number is read in the reference's
  unit, and a scaled reply is compared with the reference as written and in
  millions, the unit most of the questions that name one use.
- A question asks for a percentage when it says "percent", "percentage", or
  "units of percents", or has a ``%`` that does not follow a figure: "EBITDA %
  margin" asks for one, and "a 21% tax rate" does not. Such a question makes a
  bare reference a percentage, and a fraction then matches a percentage of the
  same value: ``0.061`` matches ``6.1%``. On a question that does not ask for
  one, a percentage is read as a fraction only against a reference below 1,
  and it must be within 1%, because the reply rounded the percentage and not
  the fraction. A percentage that matches only within the question's rounding
  is scored ``percent_for_fraction``. A currency amount never matches a
  percentage.
- With no rounding stated in the question, the tolerance is 1% of the
  reference. A reply written no more precisely than the reference may also
  differ by less than half a unit in its own last written place, up to 5% of
  the reference, which accepts a value rounded to the reply's precision:
  ``$5 billion`` matches 4,812 million, and ``0.6`` matches ``0.61``, but
  ``0.64`` does not match ``0.6``.
- A question that states a rounding ("round your answer to two decimal
  places", "to three significant figures") replaces the reply's own rounding
  with the question's. A reply written to the place the question asks for, or
  finer, matches within 1% or when it differs by less than half a unit in that
  place. A reply written more coarsely must round to the reference at that
  place. Under two decimal places, ``7.39`` matches ``7.38`` and ``7.4`` does
  not.
- The sign must agree. A minus sign makes a reply negative. Parentheses, or a
  word for a fall such as ``decrease``, ``loss``, or ``outflow`` right before
  the number, make it negative when the reference is negative or the question
  asks for a change ("change", "growth", "increase", "CAGR"). Otherwise they
  describe the item: ``(4,812)`` and "an outflow of $4,812 million" match
  ``$4812.00``, while "a decrease of 6.1%" does not match a change of
  ``6.1%``. A value that matches only with the other sign is ``wrong_sign``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass


_SCALES: dict[str, float] = {
    "thousand": 1e3,
    "thousands": 1e3,
    "k": 1e3,
    "million": 1e6,
    "millions": 1e6,
    "mn": 1e6,
    "mm": 1e6,
    "mil": 1e6,
    "m": 1e6,
    "billion": 1e9,
    "billions": 1e9,
    "bn": 1e9,
    "b": 1e9,
    "trillion": 1e12,
    "trillions": 1e12,
    "tn": 1e12,
}
_SINGLE_LETTER = {"k", "m", "b"}
_MONTH = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
    r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?"
)

_NUMBER = re.compile(r"(?<![\w.,'/\\])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)(?![\d/]|\.\d)")
_PREFIX = re.compile(
    r"(?P<sign>[-−])?\s*(?P<lead>US\$|C\$|\$|USD|CAD|EUR|€|£)?\s*(?P<paren>\()?\s*(?P<sign2>[-−])?\s*"
    r"(?P<currency>US\$|C\$|\$|USD|CAD|EUR|€|£)?\s*(?P<sign3>[-−])?\s*$",
    re.IGNORECASE,
)
_SUFFIX = re.compile(
    r"^(?P<space>\s*)(?P<shut>\))?\s*(?:(?P<percent>%|percent\b|per\s+cent\b|pct\b)|(?P<bps>bps\b|basis\s+points?\b)"
    r"|(?P<scale>thousands?|millions?|billions?|trillions?|mn|mm|mil|bn|tn|k|m|b)\b|(?P<times>x\b|times\b))?"
    r"(?P<rest>\s*(?:USD\b|dollars?\b)?\s*(?P<close>\))?)",
    re.IGNORECASE,
)
_YEAR_BEFORE = re.compile(
    r"\b(?:fy|fiscal|year|years|in|of|since|from|to|for|during|ended|ending|through|between|and|vs|versus|by)\.?\s*$",
    re.IGNORECASE,
)
_YEAR_AFTER = re.compile(r"^\s*(?:[A-Za-z]|:|[-–/]\s*\d)")
# What may sit between two bounds or two alternatives: the first one's unit and
# closing parenthesis, the joining word, then the second one's sign and currency.
_RANGE = re.compile(
    r"^\s*(?:%|percent|million|billion|thousand|mn|bn|[kmb]\b|x)?\s*\)?\s*"
    r"(?:(?:in|for|during)\s+(?:fiscal\s+|fy\s*)?(?:19|20)\d\d\s*,?\s*)?(?:[-–—]|\bto\b|\band\b|\bor\b)\s*"
    r"\(?\s*[-−]?\s*(?:US\$|\$|USD)?\s*\(?\s*[-−]?\s*$",
    re.IGNORECASE,
)
_FROM = re.compile(r"\bfrom\s*(?:US\$|C\$|\$|USD)?[\s(\-−]*$", re.IGNORECASE)
_FALL_WORD = re.compile(
    r"(?:decrease[sd]?|declin(?:e|ed|es|ing)|drop(?:ped|s)?|f[ae]ll|falling|lower|down|negative|"
    r"loss(?:es)?|contract(?:ed|ion)|shr[auo]nk|reduc(?:ed|tion)|outflow)",
    re.IGNORECASE,
)
# Words that may sit between a word for a fall and its number: "a decrease of
# approximately 6.1%", "a loss of USD 5 million".
_FILLER = frozenset(
    {"of", "by", "a", "an", "the", "about", "approximately", "around", "roughly", "nearly", "almost", "some"}
    | {"was", "is", "were", "at", "usd", "us", "cad", "eur"}
)
_ANSWER_LINE = re.compile(r"^\W*(?:final\s+)?answer\W*?[:：]\s*(?P<rest>.*)$", re.IGNORECASE)
_BOXED = re.compile(r"\\boxed\{([^{}]*)\}")
_BULLET = re.compile(r"^[-•]\s+")
_NOT_STATED = re.compile(
    r"\bnot\s+(?:stated|given|provided|available|disclosed|reported|shown|included|mentioned|found|present)\b"
    r"|\bcannot\s+(?:be\s+)?(?:determined|calculated|computed|found|answered)\b"
    r"|\b(?:does|do|did)\s+not\s+(?:give|provide|state|include|contain|show|disclose|report|mention)\b"
    r"|\bnone\s+of\s+the\b|\binsufficient\b|\bunable\s+to\b|\bno\s+(?:information|data)\b",
    re.IGNORECASE,
)
_ZERO_ANSWER = re.compile(r"^\W*(?:zero|none|nil)\W*$", re.IGNORECASE)
_QUESTION_UNIT = re.compile(
    r"(?:\b(?:in|units?\s+of)\s+(?:USD\s+|US\$\s*|US\s+dollars\s+|\$\s*)?|\b(?:USD|US\$)\s*\(?\s*|\(\s*(?:in\s+)?(?:USD\s+|\$\s*)?)"
    r"(?P<scale>thousands?|millions?|billions?)\b",
    re.IGNORECASE,
)
_ROUNDING = re.compile(
    r"\bround(?:ed|ing)?\b[^.?]*?\b(?:to|at)\s+(?:the\s+)?(?P<digits>one|two|three|four|five|\d+)\s+"
    r"(?P<kind>decimal|significant)",
    re.IGNORECASE,
)
_NEAREST_WHOLE = re.compile(r"\bround(?:ed|ing)?\b[^.?]*?\bnearest\s+(?:whole\s+number|integer)\b", re.IGNORECASE)
_WORD_DIGITS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
_CHANGE_QUESTION = re.compile(r"\b(?:change[sd]?|growth|grow|grew|increase[sd]?|difference|cagr)\b", re.IGNORECASE)
_FALL_QUESTION = re.compile(r"\b(?:decrease[sd]?|declin\w*|drop\w*|fall|fell|reduc\w*)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Quantity:
    """One number as a text states it.

    Parameters
    ----------
    value : float
        The number as written, negative after a minus sign or parentheses,
        before any scale.
    scale : float or None
        The multiplier a scale word gives, or None when there is none.
    percent : bool
        Whether the number is a percentage.
    decimals : int
        Digits written after the decimal point.
    sign : str
        ``"minus"`` or ``"paren"`` for what made the value negative, else ``""``.
    text : str
        The digits as they appear.
    currency : bool
        Whether a currency sign or code precedes the number.
    start, end : int
        Where the digits sit in the text that was parsed.
    """

    value: float
    scale: float | None
    percent: bool
    decimals: int
    sign: str
    text: str
    currency: bool = False
    start: int = 0
    end: int = 0

    @property
    def has_unit(self) -> bool:
        """Return whether a currency, a scale, or a percent comes with the number."""
        return self.currency or self.scale is not None or self.percent


def _unescape(text: str) -> str:
    """Undo LaTeX escapes and split a currency code off its digits."""
    text = text.replace("\\%", "%").replace("\\$", "$").replace("\\,", ",").replace("\u2009", "")
    return re.sub(r"(?i)\b(USD|CAD|EUR)(?=\d)", r"\1 ", text)


def _normalise(text: str) -> str:
    """Undo LaTeX escapes, unwrap boxed answers, and split currency codes off."""
    return _BOXED.sub(r"\1", _unescape(text))


def _sign(text: str, base: int, prefix: re.Match[str] | None) -> str:
    """Return "minus" when a minus sign in the prefix is not glued to a word or digit.

    Only the character before the sign itself decides, so "approximately -5%"
    keeps its sign and "5-7" does not gain one.
    """
    if prefix is None:
        return ""
    for name in ("sign", "sign2", "sign3"):
        if prefix.group(name):
            at = base + prefix.start(name)
            if at == 0 or not text[at - 1].isalnum():
                return "minus"
    return ""


def parse_quantities(text: str, *, skip_years: bool = True) -> list[Quantity]:
    """Return every quantity a text states, in order.

    Parameters
    ----------
    text : str
        Any answer text.
    skip_years : bool, optional
        Leave out integers that read as years, under the rule in the module
        docstring.

    Returns
    -------
    list of Quantity
        In the order they appear.
    """
    text = _normalise(text or "")
    found: list[Quantity] = []
    for match in _NUMBER.finditer(text):
        token = match.group(1)
        base = max(0, match.start() - 16)
        before = text[base : match.start()]
        after = text[match.end() : match.end() + 24]
        if re.match(r"-[A-Za-z]", after):
            continue
        prefix = _PREFIX.search(before)
        suffix = _SUFFIX.match(after)
        currency = bool(prefix and (prefix.group("currency") or prefix.group("lead")))
        sign = _sign(text, base, prefix)
        closed = suffix and (suffix.group("close") or suffix.group("shut"))
        if not sign and prefix and prefix.group("paren") and closed:
            sign = "paren"
        scale_word = (suffix.group("scale") or "").lower() if suffix else ""
        fused = bool(re.match(r"[A-Za-z]", after))
        if scale_word in _SINGLE_LETTER and not currency:
            if fused and not ("," in token or "." in token):
                # "3M" is a name; "4,812M" and "6.5B" are amounts.
                continue
            if not fused:
                scale_word = ""
        elif fused and not scale_word and not (suffix and (suffix.group("percent") or suffix.group("times"))):
            # Digits fused to a word that is not a scale, such as "2nd".
            continue
        percent = bool(suffix and (suffix.group("percent") or suffix.group("bps")))
        digits = token.replace(",", "")
        value = float(digits)
        decimals = len(digits.split(".")[1]) if "." in digits else 0
        if suffix and suffix.group("bps"):
            value, decimals = value / 100, decimals + 2
        plain_integer = decimals == 0 and "," not in token and not currency and not percent and not scale_word
        month_before = re.search(_MONTH + r"\s*$", before, re.IGNORECASE)
        if plain_integer and value <= 31 and month_before and re.match(r"^,?\s*(?:19|20)\d\d\b", after):
            continue
        year_like = plain_integer and len(digits) == 4 and 1900 <= value <= 2099
        dated = re.search(_MONTH + r"\s*\d{1,2},?\s*$", before, re.IGNORECASE)
        if skip_years and year_like and (_YEAR_BEFORE.search(before) or _YEAR_AFTER.match(after) or dated):
            continue
        found.append(
            Quantity(
                value=-value if sign else value,
                scale=_SCALES.get(scale_word) if scale_word else None,
                percent=percent,
                decimals=decimals,
                sign=sign,
                text=token,
                currency=currency,
                start=match.start(),
                end=match.end(),
            )
        )
    return found


def final_answer(reply: str) -> tuple[str, str]:
    r"""Return the reply's answer text and where it came from.

    Returns
    -------
    tuple of str
        The text after the last ``ANSWER:`` marker, or the next non-empty line
        less a leading bullet when the marker stands alone, and
        ``"answer_line"``; else the last ``\boxed{}`` content and ``"boxed"``;
        else the last line holding a number and ``"last_number_line"``; else
        the last line and ``"last_line"``; or ``""`` and ``"none"``.
    """
    text = _unescape(reply or "")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for index in range(len(lines) - 1, -1, -1):
        marked = _ANSWER_LINE.match(lines[index].replace("*", ""))
        if marked:
            rest = marked.group("rest").strip()
            if not rest and index + 1 < len(lines):
                rest = _BULLET.sub("", lines[index + 1].replace("*", "").strip())
            return _BOXED.sub(r"\1", rest), "answer_line"
    boxed = _BOXED.findall(text)
    if boxed:
        return boxed[-1].strip(), "boxed"
    for line in reversed(lines):
        if parse_quantities(line):
            return line, "last_number_line"
    return (lines[-1], "last_line") if lines else ("", "none")


def question_scale(question: str) -> float | None:
    """Return the scale a question asks for, such as 1e6 for "in USD millions"."""
    match = _QUESTION_UNIT.search(question or "")
    if not match:
        return None
    word = match.group("scale").lower()
    return _SCALES[word if word.endswith("s") else word + "s"]


@dataclass(frozen=True)
class Precision:
    """The rounding a question asks for.

    Parameters
    ----------
    digits : int
        Decimal places, or significant figures when ``significant`` is set.
    significant : bool
        Whether ``digits`` counts significant figures.
    """

    digits: int
    significant: bool = False

    def half_unit(self, reference: float) -> float:
        """Return half a unit in the last place this rounding keeps.

        For significant figures, that place depends on the reference's size.
        """
        if self.significant and reference != 0:
            return 0.5 * 10.0 ** (math.floor(math.log10(abs(reference))) - self.digits + 1)
        return 0.5 * 10.0 ** (-self.digits)


def stated_precision(question: str) -> Precision | None:
    """Return the rounding a question asks for, such as two decimal places, or None."""
    match = _ROUNDING.search(question or "")
    if match:
        word = match.group("digits").lower()
        digits = _WORD_DIGITS[word] if word in _WORD_DIGITS else int(word)
        return Precision(digits, significant=match.group("kind").lower() == "significant")
    if _NEAREST_WHOLE.search(question or ""):
        return Precision(0)
    return None


def percent_question(question: str) -> bool:
    """Return whether a question asks for a percentage.

    A ``%`` or "percent" that follows a figure, as in "a 21% tax rate", states
    a figure in the question and does not count.
    """
    text = question or ""
    if re.search(r"\bunits?\s+of\s+percents?\b", text, re.IGNORECASE):
        return True
    for match in re.finditer(r"%|\bpercent(?:age)?s?\b", text, re.IGNORECASE):
        before = text[: match.start()].rstrip()
        if not before or not before[-1].isdigit():
            return True
    return False


def change_question(question: str) -> bool:
    """Return whether a question asks for a signed change, such as a growth rate.

    A question about the size of a fall ("by how much did costs decrease") is
    not one, because a reply that names the fall agrees with it.
    """
    text = question or ""
    return bool(_CHANGE_QUESTION.search(text)) and not _FALL_QUESTION.search(text)


def reference_quantity(answer: str) -> Quantity | None:
    """Return the reference's value when the whole reference is one quantity.

    ``$4812.00``, ``2.37``, ``6.1%``, and ``-0.07`` qualify. A sentence such as
    "The ratio is 2.37" does not, so prose references are left to a judge.
    """
    text = (answer or "").strip().rstrip(".")
    quantities = parse_quantities(text, skip_years=False)
    if len(quantities) != 1:
        return None
    leftover = re.sub(r"[\d,.$%()\s\-−]|USD|million|billion|thousand|mn|bn|percent", "", text, flags=re.IGNORECASE)
    return quantities[0] if not leftover else None


def _depths(text: str) -> list[int]:
    """Return how many parentheses enclose each character of a text."""
    depths: list[int] = []
    depth = 0
    for char in text:
        if char == ")":
            depth = max(0, depth - 1)
        depths.append(depth)
        if char == "(":
            depth += 1
    return depths


def choose(text: str, quantities: list[Quantity]) -> tuple[Quantity, bool]:
    """Return the quantity an answer text states, and whether it is part of a range."""
    depth = _depths(text)
    # A quantity in its own accounting parentheses, "(0.4)%", is not set aside.
    pool = [q for q in quantities if depth[q.start] - (q.sign == "paren") == 0] or quantities
    equals = [i for i, char in enumerate(text) if char == "=" and depth[i] == 0]
    if equals:
        pool = [q for q in pool if q.start > equals[-1]] or pool
    chosen = next((q for q in pool if q.has_unit), pool[0])
    following = [q for q in quantities if q.start >= chosen.end]
    preceding = [q for q in quantities if q.end <= chosen.start]
    after = following[0] if following and _RANGE.match(text[chosen.end : following[0].start]) else None
    before = preceding[-1] if preceding and _RANGE.match(text[preceding[-1].end : chosen.start]) else None
    # "Decreased from 12.9% to (0.4)%" states the second value; it is not a range.
    if after is not None and _FROM.search(text[: chosen.start]):
        return after, False
    if before is not None and _FROM.search(text[: before.start]):
        return chosen, False
    return chosen, after is not None or before is not None


@dataclass(frozen=True)
class NumericVerdict:
    """How one reply was scored against a numeric reference.

    Parameters
    ----------
    verdict : str
        ``correct``; ``wrong_sign`` when the magnitude matches and the sign does
        not; ``wrong_scale`` when the value matches at another power of a
        thousand or of a hundred; ``percent_for_fraction`` for a percentage
        read as a fraction that matches only within the question's rounding;
        ``wrong_value``; ``range`` for a reply that gives two bounds or two
        alternatives; ``abstained`` for a reply that says the value is not
        stated; or ``no_number`` for a reply with no quantity.
    stated : float or None
        The reply's value in the reference's unit, when it stated one.
    reference : float
        The reference value as written.
    source : str
        Where the answer text came from, from :func:`final_answer`.
    """

    verdict: str
    stated: float | None
    reference: float
    source: str

    @property
    def correct(self) -> bool:
        """Return whether the reply matches."""
        return self.verdict == "correct"


def _close(  # noqa: PLR0913 - a reading, its precision, and the rules that apply
    value: float,
    step: float,
    reference: Quantity,
    rel_tol: float,
    precision: Precision | None,
    *,
    rounding: bool = True,
) -> bool:
    """Return whether a reading, written to ``step``, matches the reference.

    ``rounding`` off leaves only the relative tolerance. The rounding
    allowances are open intervals: a reply exactly half a unit away does not
    match, because it could round either way.
    """
    target = reference.value
    gap = abs(value - target)
    slack = 1e-9 * max(1.0, abs(target))
    within = gap <= rel_tol * abs(target) + slack
    if not rounding:
        return within
    if precision is not None:
        half = precision.half_unit(target)
        if step > 2 * half * (1 + 1e-9):
            # Coarser than the question asks, so it must round to the reference.
            return gap < half - slack
        return within or gap < half - slack
    if within:
        return True
    if step >= 10.0 ** (-reference.decimals) * (1 - 1e-9):
        # The reply is no more precise than the reference, so allow its rounding.
        return gap < min(0.5 * step, 0.05 * abs(target)) - slack
    return False


def _readings(
    stated: Quantity, reference: Quantity, unit: float | None, ref_percent: bool
) -> list[tuple[float, float, bool]]:
    """Return each allowed reading of the stated value, with its precision.

    Readings and precisions are in the reference's unit. The flag marks a
    percentage read as a fraction, which matches within the relative tolerance
    only.
    """
    step = 10.0 ** (-stated.decimals)
    if stated.percent and not ref_percent:
        return [(stated.value / 100, step / 100, True)] if abs(reference.value) < 1 else []
    if ref_percent and not stated.percent and stated.currency:
        return []
    ref_scale = reference.scale or unit or 1.0
    own = stated.scale or unit or ref_scale
    readings = [(stated.value * own / ref_scale, step * own / ref_scale, False)]
    if stated.scale is None and own != 1.0:
        # A bare number may be written in full: "$4,812,000,000" for "in USD millions".
        readings.append((stated.value / ref_scale, step / ref_scale, False))
    if stated.scale is not None and reference.scale is None and unit is None:
        readings.append((stated.value * stated.scale / 1e6, step * stated.scale / 1e6, False))
    if ref_percent and not stated.percent:
        readings.append((stated.value * 100, step * 100, False))
    return readings


def score_numeric(  # noqa: PLR0913 - one argument per fact about the question
    reply: str,
    reference: Quantity,
    *,
    unit: float | None = None,
    percent: bool = False,
    precision: Precision | None = None,
    change: bool = False,
    rel_tol: float = 0.01,
) -> NumericVerdict:
    """Score a reply against a numeric reference.

    Parameters
    ----------
    reply : str
        The reader's whole reply.
    reference : Quantity
        From :func:`reference_quantity`.
    unit : float or None, optional
        The question's scale, from :func:`question_scale`.
    percent : bool, optional
        Whether the question asks for a percentage, from :func:`percent_question`.
    precision : Precision or None, optional
        The rounding the question states, from :func:`stated_precision`.
    change : bool, optional
        Whether the question asks for a signed change, from :func:`change_question`.
    rel_tol : float, optional
        Relative tolerance when the question states no rounding. The default is 1%.

    Returns
    -------
    NumericVerdict
        The verdict and the value the reply stated, in the reference's unit.
    """
    text, source = final_answer(reply)
    stated = _stated(_normalise(text), reference, signed=change or reference.value < 0)
    if isinstance(stated, str):
        return NumericVerdict(stated, None, reference.value, source)
    ref_percent = reference.percent or (percent and not reference.currency)
    readings = _readings(stated, reference, unit, ref_percent)
    first = readings[0][0] if readings else None
    return NumericVerdict(_match(readings, reference, rel_tol, precision), first, reference.value, source)


def _falls_before(prefix: str) -> bool:
    """Return whether a word for a fall precedes a number, past filler words."""
    for word in reversed(re.findall(r"[A-Za-z]+", prefix)[-5:]):
        if word.lower() not in _FILLER:
            return bool(_FALL_WORD.fullmatch(word))
    return False


def _stated(text: str, reference: Quantity, *, signed: bool) -> Quantity | str:
    """Return the stated quantity, signed for the reference, or a verdict.

    ``signed`` is set when the reference is negative or the question asks for a
    change. Then parentheses and a word for a fall right before the number make
    the value negative; otherwise they describe the item and leave it positive.
    """
    quantities = parse_quantities(text) or parse_quantities(text, skip_years=False)
    if not quantities:
        if _ZERO_ANSWER.match(text):
            return Quantity(0.0, None, False, 0, "", "0")
        return "abstained" if _NOT_STATED.search(text) else "no_number"
    stated, is_range = choose(text, quantities)
    if is_range:
        return "range"
    value = stated.value
    if stated.sign == "paren" and not signed:
        value = abs(value)
    elif signed and value > 0 and _falls_before(text[: stated.start]):
        value = -value
    return Quantity(value, stated.scale, stated.percent, stated.decimals, stated.sign, stated.text, stated.currency)


def _match(
    readings: list[tuple[float, float, bool]], reference: Quantity, rel_tol: float, precision: Precision | None
) -> str:
    """Return the verdict for the readings of a stated value."""
    if any(_close(r, p, reference, rel_tol, precision, rounding=not fraction) for r, p, fraction in readings):
        return "correct"
    if any(fraction and _close(r, p, reference, rel_tol, precision) for r, p, fraction in readings):
        return "percent_for_fraction"
    if any(_close(-r, p, reference, rel_tol, precision, rounding=not fraction) for r, p, fraction in readings):
        return "wrong_sign"
    magnitude = Quantity(abs(reference.value), reference.scale, reference.percent, reference.decimals, "", "")
    factors = (1e3, 1e-3, 1e6, 1e-6, 1e2, 1e-2)
    if reference.value != 0 and any(
        _close(abs(r * f), p * f, magnitude, rel_tol, None, rounding=not fraction)
        for r, p, fraction in readings
        for f in factors
    ):
        return "wrong_scale"
    return "wrong_value"


__all__ = [
    "NumericVerdict",
    "Precision",
    "Quantity",
    "change_question",
    "choose",
    "final_answer",
    "parse_quantities",
    "percent_question",
    "question_scale",
    "reference_quantity",
    "score_numeric",
    "stated_precision",
]
