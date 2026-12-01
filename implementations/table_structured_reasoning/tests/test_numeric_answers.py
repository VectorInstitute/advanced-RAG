"""The numeric parser reads units, scale words, percentages, signs, and rounding.

Every figure here is invented. None is a FinanceBench reference value, which
``test_outputs.py`` checks.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from numeric_answers import (  # noqa: E402
    Precision,
    change_question,
    final_answer,
    parse_quantities,
    percent_question,
    question_scale,
    reference_quantity,
    score_numeric,
    stated_precision,
)


def values(text: str) -> list[tuple[float, float | None, bool]]:
    return [(q.value, q.scale, q.percent) for q in parse_quantities(text)]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("$4,812 million", [(4812.0, 1e6, False)]),
        ("$4.812 billion", [(4.812, 1e9, False)]),
        ("$3,105mn", [(3105.0, 1e6, False)]),
        ("USD 3.2bn", [(3.2, 1e9, False)]),
        ("USD4,812 million", [(4812.0, 1e6, False)]),
        ("$6.5B", [(6.5, 1e9, False)]),
        ("4,812M", [(4812.0, 1e6, False)]),
        ("$200k", [(200.0, 1e3, False)]),
        ("12.6%", [(12.6, None, True)]),
        ("12.6 percent", [(12.6, None, True)]),
        ("30 bps", [(0.3, None, True)]),
        ("2.37x", [(2.37, None, False)]),
        ("-0.07", [(-0.07, None, False)]),
        ("−4.5%", [(-4.5, None, True)]),
        ("$(4,812)", [(-4812.0, None, False)]),
        ("-$12.5 million", [(-12.5, 1e6, False)]),
        ("approximately -5%", [(-5.0, None, True)]),
        (".61", [(0.61, None, False)]),
    ],
)
def test_parse_reads_scale_percent_and_sign(text, expected):
    assert values(text) == expected


@pytest.mark.parametrize(
    "text",
    ["FY2022", "in 2021 and 2022", "Q2", "the 10-K", "3M", "12/31/2022", "Jun'23", "December 31, 2022"],
)
def test_parse_skips_years_names_and_dates(text):
    assert parse_quantities(text) == []


def test_a_year_like_value_with_no_year_context_is_kept():
    assert [q.value for q in parse_quantities("2015 (up from 1400)")] == [2015.0, 1400.0]


def test_a_hyphen_between_numbers_is_not_a_sign():
    assert values("FY2017-FY2019 average 6.1%") == [(6.1, None, True)]
    assert values("a range of 5-7") == [(5.0, None, False), (7.0, None, False)]


def test_latex_escapes_and_boxed_answers():
    assert values(r"\boxed{12.6\%}") == [(12.6, None, True)]


@pytest.mark.parametrize(
    ("question", "scale"),
    [
        ("What is capex (in USD millions) for ACME?", 1e6),
        ("How much (in USD billions) did it pay?", 1e9),
        ("Answer in USD thousands.", 1e3),
        ("Answer in USD million.", 1e6),
        ("What is the figure in US$ millions?", 1e6),
        ("Give the amount, USD (millions).", 1e6),
        ("Give USD billion.", 1e9),
        ("Answer in units of percents.", None),
        ("What is the ratio?", None),
    ],
)
def test_question_scale(question, scale):
    assert question_scale(question) == scale


def test_percent_questions():
    assert percent_question("Answer in units of percents.")
    assert percent_question("What is the margin as a percentage?")
    assert percent_question("What is the change in EBITDA % margin?")
    assert not percent_question("What is the ratio?")
    assert not percent_question("What is the tax in USD millions, assuming a 21% tax rate?")


@pytest.mark.parametrize(
    ("question", "precision"),
    [
        ("What is the ratio? Round your answer to two decimal places.", Precision(2)),
        ("Give the share in percent, rounded to one decimal place.", Precision(1)),
        ("Give the amount, rounded to three significant figures.", Precision(3, significant=True)),
        ("Round to the nearest whole number.", Precision(0)),
        ("What is the ratio?", None),
    ],
)
def test_stated_precision(question, precision):
    assert stated_precision(question) == precision


def test_change_questions():
    assert change_question("What is the year-over-year change in revenue?")
    assert change_question("What is the 3 year revenue CAGR?")
    assert not change_question("By how much did costs decrease?")
    assert not change_question("What is capex?")


@pytest.mark.parametrize("answer", ["$4812.00", "2.37", "6.1%", "-0.07", "0", "$0.45"])
def test_bare_references_qualify(answer):
    assert reference_quantity(answer) is not None


@pytest.mark.parametrize(
    "answer", ["The ratio is 2.37", "Yes", "ACME turned inventory 6.1 times in FY 2022.", "Retail"]
)
def test_prose_references_do_not(answer):
    assert reference_quantity(answer) is None


def test_final_answer_line_wins_over_working():
    reply = "Capex was 4,812 in 2022 and 2,957 in 2021.\n**Answer:** $4,812 million"
    assert final_answer(reply) == ("$4,812 million", "answer_line")


def test_an_answer_on_the_line_after_the_marker_is_read():
    assert final_answer("Working.\nANSWER:\n$4,812 million") == ("$4,812 million", "answer_line")


def test_a_bullet_on_the_line_after_the_marker_is_not_a_sign():
    assert final_answer("Working.\nANSWER:\n- $7,341 million") == ("$7,341 million", "answer_line")


def test_a_boxed_value_in_the_working_does_not_replace_the_answer_line():
    assert final_answer("So \\boxed{2.0} at first.\nANSWER: 2.37") == ("2.37", "answer_line")


def test_a_boxed_value_is_the_answer_when_there_is_no_marker():
    assert final_answer("The ratio is \\boxed{2.37}.\nThat is all.") == ("2.37", "boxed")


def test_final_answer_falls_back_to_the_last_number_line():
    assert final_answer("It rose.\nThe value is 12.5.\nThat is all.") == ("The value is 12.5.", "last_number_line")


def score(reply: str, reference: str, question: str = "") -> str:
    ref = reference_quantity(reference)
    assert ref is not None
    return score_numeric(
        reply,
        ref,
        unit=question_scale(question),
        percent=percent_question(question),
        precision=stated_precision(question),
        change=change_question(question),
    ).verdict


MILLIONS = "What were Instruments net revenues in FY2022 (in USD millions)?"


@pytest.mark.parametrize(
    "reply",
    [
        "ANSWER: $4,812 million",
        "ANSWER: 4812",
        "ANSWER: $4.812 billion",
        "ANSWER: $4,812,000,000",
        "ANSWER: 4,850",
        "ANSWER: $4.81 billion",
        "ANSWER: 4,812M",
        "ANSWER: USD4,812 million",
    ],
)
def test_scale_words_and_the_question_unit_match(reply):
    assert score(reply, "$4812.00", MILLIONS) == "correct"


@pytest.mark.parametrize(
    ("reply", "verdict"),
    [
        ("ANSWER: $7,341", "correct"),
        ("ANSWER: $7,341 million", "correct"),
        ("ANSWER: $7.341 billion", "correct"),
        ("ANSWER: $7,341 thousand", "wrong_scale"),
        ("ANSWER: $7.341 million", "wrong_scale"),
        ("ANSWER: $7,341 billion", "wrong_scale"),
    ],
)
def test_with_no_unit_a_scaled_reply_is_read_as_written_or_in_millions(reply, verdict):
    assert score(reply, "$7341.00", "What were ACME's FY2031 widget sales?") == verdict


def test_a_value_off_by_a_thousand_is_wrong_scale():
    assert score("ANSWER: $4,812 thousand", "$4812.00", MILLIONS) == "wrong_scale"


def test_one_percent_tolerance_is_the_edge():
    assert score("ANSWER: 4,860", "$4812.00", MILLIONS) == "correct"
    assert score("ANSWER: 4,861", "$4812.00", MILLIONS) == "wrong_value"


def test_rounding_to_the_replys_precision_is_capped():
    assert score("ANSWER: $5 billion", "$4812.00", MILLIONS) == "correct"
    assert score("ANSWER: $6 billion", "$4812.00", MILLIONS) == "wrong_value"


@pytest.mark.parametrize(
    ("reply", "verdict"),
    [
        ("ANSWER: 6.1%", "correct"),
        ("ANSWER: 0.061", "correct"),
        ("ANSWER: 6.1", "correct"),
        ("ANSWER: 6.3%", "wrong_value"),
    ],
)
def test_a_fraction_matches_a_percentage_reference(reply, verdict):
    assert score(reply, "6.1%") == verdict


def test_a_bare_reference_on_a_percent_question_is_a_percentage():
    assert score("ANSWER: 6.1%", "6.1", "Answer in units of percents.") == "correct"


def test_a_figure_in_the_question_does_not_make_it_a_percent_question():
    question = "What is the tax in USD millions, assuming a 21% tax rate?"
    assert score("ANSWER: $7,341 million", "7341.00", question) == "correct"


def test_a_percentage_is_read_as_a_fraction_within_one_percent_only():
    assert score("ANSWER: 6.1%", "0.061") == "correct"
    assert score("ANSWER: 6.4%", "0.061") == "wrong_value"
    rounded = "What is the return on assets? Round your answer to two decimal places."
    assert score("ANSWER: 0.0146", "0.01", rounded) == "correct"
    assert score("ANSWER: 1.46%", "0.01", rounded) == "percent_for_fraction"


def test_a_percentage_does_not_match_a_ratio_above_one():
    assert score("ANSWER: 237%", "2.37") == "wrong_value"


def test_currency_never_matches_a_percentage():
    assert score("ANSWER: $0.45", "0.45%") == "wrong_value"


def test_rounding_tolerance_applies_only_to_a_reply_no_finer_than_the_reference():
    assert score("ANSWER: 0.614", "0.61") == "correct"
    assert score("ANSWER: 0.6", "0.61") == "correct"
    assert score("ANSWER: 0.64", "0.6") == "wrong_value"
    assert score("ANSWER: 2.4", "2") == "wrong_value"
    assert score("ANSWER: 0.3%", "0.00") == "wrong_value"


def test_the_rounding_allowance_excludes_its_boundary():
    # 4.7 is half a unit of its own last place from 4.65.
    assert score("ANSWER: 4.7", "4.65") == "wrong_value"
    assert score("ANSWER: 4.69", "4.65") == "correct"


TWO_PLACES = "What is the ratio? Round your answer to two decimal places."


@pytest.mark.parametrize(
    ("reply", "reference", "verdict"),
    [
        ("ANSWER: 7.38", "7.38", "correct"),
        ("ANSWER: 7.39", "7.38", "correct"),
        ("ANSWER: 7.4", "7.38", "wrong_value"),
        ("ANSWER: 0.149", "0.1", "wrong_value"),
        ("ANSWER: 0.104", "0.1", "correct"),
        ("ANSWER: 6.17%", "6.1%", "wrong_value"),
        ("ANSWER: 6.104%", "6.1%", "correct"),
        ("ANSWER: 0.3", "0", "wrong_value"),
        ("ANSWER: 0.004", "0", "correct"),
        ("ANSWER: -0.075", "-0.07", "wrong_value"),
        ("ANSWER: -0.0749", "-0.07", "correct"),
    ],
)
def test_a_stated_rounding_sets_the_precision(reply, reference, verdict):
    assert score(reply, reference, TWO_PLACES) == verdict


def test_decimal_places_and_significant_figures_differ():
    assert score("ANSWER: 0.06", "0.0612", TWO_PLACES) == "correct"
    figures = "What is the ratio? Round your answer to two significant figures."
    assert score("ANSWER: 0.061", "0.0612", figures) == "correct"
    assert score("ANSWER: 0.06", "0.0612", figures) == "wrong_value"


@pytest.mark.parametrize(
    ("reply", "verdict"),
    [
        ("ANSWER: -0.07", "correct"),
        ("ANSWER: (0.07)", "correct"),
        ("ANSWER: a decrease of 0.07", "correct"),
        ("ANSWER: approximately -0.07", "correct"),
        ("ANSWER: 0.07", "wrong_sign"),
        ("ANSWER: Despite lower costs, the margin rose 0.07", "wrong_sign"),
    ],
)
def test_signs_against_a_negative_reference(reply, verdict):
    assert score(reply, "-0.07") == verdict


@pytest.mark.parametrize(
    "reply",
    ["ANSWER: (4,812)", "ANSWER: an outflow of $4,812 million", "ANSWER: net loss of $4,812 million"],
)
def test_parentheses_and_direction_words_do_not_flip_a_positive_amount(reply):
    assert score(reply, "$4812.00", MILLIONS) == "correct"


CHANGE = "What is the year-over-year change in ACME's margin?"


@pytest.mark.parametrize(
    ("reply", "verdict"),
    [
        ("ANSWER: 6.1%", "correct"),
        ("ANSWER: an increase of 6.1%", "correct"),
        ("ANSWER: a decrease of 6.1%", "wrong_sign"),
        ("ANSWER: (6.1%)", "wrong_sign"),
    ],
)
def test_a_fall_against_a_positive_change_is_wrong_sign(reply, verdict):
    assert score(reply, "6.1%", CHANGE) == verdict


def test_a_minus_sign_against_a_positive_reference_is_wrong_sign():
    assert score("ANSWER: -$4,812 million", "$4812.00", MILLIONS) == "wrong_sign"


def test_a_negative_amount_after_a_word_keeps_its_sign():
    assert score("ANSWER: Net income was -$4,812 million", "-4812", MILLIONS) == "correct"


@pytest.mark.parametrize(
    "reply",
    [
        "ANSWER: 10-15%",
        "ANSWER: between 10% and 15%",
        "ANSWER: 4.7 to 5.0",
        "ANSWER: 10 – 15%",
        "ANSWER: -6.4% to -3.1%",
        "ANSWER: between -6.4% and -3.1%",
        "ANSWER: (6.4%) to (3.1%)",
        "ANSWER: 9.2% or 11.8%",
    ],
)
def test_ranges_and_alternatives_are_not_answers(reply):
    assert score(reply, "-6.4%") == "range"


def test_abstentions_and_missing_numbers():
    assert score("ANSWER: NOT STATED", "2.37") == "abstained"
    assert score("ANSWER: None of the excerpts give this figure", "2.37") == "abstained"
    assert score("ANSWER: unclear", "2.37") == "no_number"


def test_not_stated_in_the_working_does_not_abstain_a_stated_answer():
    assert score("The 2021 value is not stated.\nANSWER: 2.37", "2.37") == "correct"


def test_zero_words():
    assert score("ANSWER: None", "0") == "correct"
    assert score("ANSWER: $0", "0") == "correct"
    assert score("ANSWER: None of the excerpts give this figure", "0") == "abstained"


@pytest.mark.parametrize(
    "reply",
    [
        "ANSWER: 2.37 (revenue 6,120 / PP&E 2,582)",
        "ANSWER: 6,120 / 2,582 = 2.37",
        "ANSWER: DPO = 365 / 5.58 = 2.37",
        "ANSWER: 2.37x",
        "ANSWER: 2.37 (= 6,120 / 2,582)",
    ],
)
def test_the_scored_quantity_is_the_result(reply):
    assert score(reply, "2.37") == "correct"


def test_a_quantity_in_a_trailing_parenthesis_does_not_take_over():
    assert score("ANSWER: $7,341 million (FY2021 = $6,812 million)", "$7341.00", MILLIONS) == "correct"


@pytest.mark.parametrize(
    ("reply", "reference", "question"),
    [
        ("ANSWER: $(4,812) million", "$4812.00", MILLIONS),
        ("ANSWER: $(4.812) billion", "$4812.00", MILLIONS),
        ("ANSWER: (2.9)%", "-2.9%", ""),
    ],
)
def test_a_scale_or_percent_after_accounting_parentheses_is_read(reply, reference, question):
    assert score(reply, reference, question) == "correct"


def test_a_quantity_in_its_own_parentheses_is_not_set_aside():
    assert values("(2.9)%") == [(-2.9, None, True)]
    assert score("ANSWER: (0.4)% in 2031 compared to 12.9% in 2030", "-0.4%") == "correct"


def test_after_from_the_second_value_is_the_answer():
    assert score("ANSWER: Decreased from 12.9% to (0.4)%", "-0.4%") == "correct"
    assert score("ANSWER: from 12.9% to (0.4)%", "12.9%") == "wrong_value"


def test_two_values_for_two_years_are_alternatives():
    reply = "ANSWER: $6,812 million in 2031 and $7,341 million in 2032"
    assert score(reply, "$7341.00", MILLIONS) == "range"


def test_the_quantity_with_a_unit_wins_over_a_bare_count():
    assert score("ANSWER: The 3 year average is 6.1%", "6.1%") == "correct"
    assert score("ANSWER: As of December 31, 2022, $4,812 million", "$4812.00", MILLIONS) == "correct"
