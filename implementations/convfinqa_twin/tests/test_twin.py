"""Fast checks for the calculator, parser and scorer: pytest implementations/convfinqa_twin/tests"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))

from twin.answer import calculate, is_correct, parse_answer  # noqa: E402
from twin.data import ABSTAIN  # noqa: E402


def test_calculator():
    assert calculate("(60.94 - 25.14) / 25.14") == pytest.approx(1.42403, rel=1e-4)
    assert calculate("$1,018 - 128") == 890
    assert calculate("-2913") == -2913
    with pytest.raises(ValueError):
        calculate("__import__('os')")


def test_parse():
    assert parse_answer('{"expression": "60.94 - 25.14", "abstain": false}', "program") == pytest.approx(35.8)
    assert parse_answer('Sure: {"answer": 0.126, "abstain": false}', "direct") == 0.126
    assert parse_answer('{"expression": "", "abstain": true}', "program") == ABSTAIN
    assert parse_answer("not json", "program") == ABSTAIN
    assert parse_answer('{"expression": "yes"}', "program") == "yes"


def test_scoring():
    assert is_correct(1.424, 1.42403)
    assert is_correct(0.126, 0.12574)  # 3-decimal rounding passes
    assert not is_correct(0.12, 0.12574)
    assert is_correct(12.574, 0.12574)  # lenient: percent form
    assert not is_correct(12.574, 0.12574, lenient=False)
    assert not is_correct(-35.8, 35.8)  # sign matters
    assert is_correct(ABSTAIN, ABSTAIN) and not is_correct(3.0, ABSTAIN)
    assert is_correct("No", "no")
