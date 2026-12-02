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


# --------------------------------------------------------------------------- #
# Extra scores (twin/metrics.py)
# --------------------------------------------------------------------------- #
import json  # noqa: E402

from twin.data import Page  # noqa: E402
from twin.metrics import (  # noqa: E402
    abstention_scores,
    classify,
    cluster_bootstrap,
    conversation_scores,
    extra_scores,
    grounding_scores,
    hit_at,
    ndcg_at,
    paired_cluster_bootstrap,
)
from twin.replay import TurnRecord  # noqa: E402


def rec(conv="c1", turn=0, rank=1, in_prompt=True, pred=1.0, gold=1.0, null=False, raw="", shown=("p1",)):
    lenient, strict = is_correct(pred, gold), is_correct(pred, gold, lenient=False)
    return TurnRecord(conv, turn, "q", "q", "p1", rank, in_prompt, pred, gold, lenient, strict, null, raw, shown, 0.5)


def test_retrieval_scores():
    rs = [rec(rank=1), rec(rank=3), rec(rank=0, in_prompt=False)]
    assert hit_at(rs, 1) == pytest.approx(0.3333, abs=1e-4)
    assert hit_at(rs, 3) == pytest.approx(0.6667, abs=1e-4)
    assert ndcg_at(rs, 5) == pytest.approx((1 + 0.5) / 3, abs=1e-4)


def test_failure_labels():
    assert classify(rec(pred=0.126, gold=0.12574)) == "correct"
    assert classify(rec(pred=12.574, gold=0.12574)) == "scale_slip"
    assert classify(rec(pred=ABSTAIN, gold=5.0)) == "false_abstain"
    assert classify(rec(pred=9.0, gold=5.0, in_prompt=False, rank=0)) == "retrieval_miss"
    assert classify(rec(pred=-35.8, gold=35.8)) == "sign_error"
    assert classify(rec(pred=9.0, gold=5.0)) == "wrong_value"


def test_conversation_scores():
    turns = [rec(turn=0), rec(turn=1, pred=9.0, gold=5.0), rec(turn=2, pred=9.0, gold=5.0), rec(conv="c2"), rec(conv="c2", turn=1)]
    got = conversation_scores(turns)
    assert got["acc_after_earlier_error"] == 0.0  # c1 turn 3 follows a miss and is also wrong
    assert got["acc_after_clean_history"] == pytest.approx(0.75)  # c1 t1, c2 t1, c2 t2 right; c1 t2 wrong
    assert got["conversation_progress"] == pytest.approx((1 / 3 + 1.0) / 2, abs=1e-4)


def test_abstention_scores():
    answerable = [rec(pred=1.0), rec(pred=ABSTAIN, gold=1.0)]
    nulls = [rec(pred=ABSTAIN, gold=ABSTAIN, null=True), rec(pred=3.0, gold=ABSTAIN, null=True)]
    got = abstention_scores(answerable, nulls)
    assert got["abstain_precision"] == 0.5 and got["abstain_recall"] == 0.5 and got["abstain_f1"] == 0.5
    assert got["selective_accuracy"] == 1.0
    assert got["coverage"] == 0.5


def test_grounding():
    page = Page("p1", "X", "2009", ("Revenue was 1,018 in 2009.",), (("a", "b"), ("rev", "128")), ())
    pages = {"p1": page}
    good = rec(raw=json.dumps({"expression": "1018 - 128"}))
    bad = rec(turn=1, raw=json.dumps({"expression": "1018 - 999"}))
    got = grounding_scores([good, bad], pages)
    assert got["ungrounded_number_rate"] == 0.25
    assert got["ungrounded_program_rate"] == 0.5
    # direct mode has no expression to check
    assert grounding_scores([rec(raw='{"answer": 3}')], pages)["ungrounded_program_rate"] is None


def test_bootstrap():
    rs = [rec(conv=f"c{i}", pred=1.0 if i % 2 else 9.0) for i in range(20)]
    point, lo, hi = cluster_bootstrap(rs, lambda r: float(r.correct), samples=500)
    assert point == 0.5 and lo < 0.5 < hi
    better = [rec(conv=f"c{i}") for i in range(20)]
    diff, lo, hi = paired_cluster_bootstrap(better, rs, lambda r: float(r.correct), samples=500)
    assert diff == 0.5 and lo > 0


def test_extra_scores_runs_end_to_end():
    out = extra_scores([rec(), rec(conv="n", pred=ABSTAIN, gold=ABSTAIN, null=True)], {})
    assert out["hit_at_1"] == 1.0 and out["abstain_recall"] == 1.0


def test_score_groups_switch_from_env():
    from twin.metrics import enabled_groups

    assert "retrieval" in enabled_groups({})
    assert enabled_groups({"TWIN_SCORES": "none"}) == []
    assert enabled_groups({"TWIN_SCORES": "retrieval,failures"}) == ["retrieval", "failures"]
    assert "grounding" not in enabled_groups({"TWIN_SCORES_SKIP": "grounding"})
    with pytest.raises(ValueError):
        enabled_groups({"TWIN_SCORES": "bogus"})
    out = extra_scores([rec()], {}, groups=["retrieval"])
    assert "hit_at_3" in out and "latency_p50_s" not in out


def test_tune_and_heldout_are_disjoint_and_stable():
    from twin.data import Conversation
    from twin.runinfo import split_conversations

    convs = [Conversation(conv_id=f"c{i}", page_id="p", company="x") for i in range(421)]
    tune, held = split_conversations(convs, "tune"), split_conversations(convs, "heldout")
    assert len(tune) == 100 and len(held) == 321
    assert not {c.conv_id for c in tune} & {c.conv_id for c in held}
    assert [c.conv_id for c in tune] == [c.conv_id for c in split_conversations(list(reversed(convs)), "tune")]


def test_prompt_obligations_survive():
    """Every must/never rule is still in the prompts (PIR 'obligation preservation'); the reference is named before the maths."""
    from twin.answer import ANSWER_SYSTEM

    for mode, text in ANSWER_SYSTEM.items():
        for needle in ("ONLY the pages", "Do not multiply by 100", "Keep the sign", "abstain", "Never swap"):
            assert needle in text, (mode, needle)
    assert ANSWER_SYSTEM["program"].index('"operands"') < ANSWER_SYSTEM["program"].index('"expression"')


def test_program_reply_with_refers_to_parses():
    from twin.answer import parse_answer

    assert parse_answer('{"operands": [{"item": "equipment rents payable", "year": "2007", "value": 103}], "expression": "-10/103", "abstain": false}', "program") == -0.0970874


def test_contracts_roundtrip_and_prior_turn_anchor():
    from twin.answer import ANSWER_SYSTEM, answer_prompt, parse_reply_value
    from twin.contracts import REPLY_EXAMPLE, ProgramReply

    assert ProgramReply.model_validate_json(REPLY_EXAMPLE.model_dump_json()) == REPLY_EXAMPLE
    value, ops = parse_reply_value('{"operands":[{"item":"equipment rents payable","year":"2007","value":103}],"expression":"-10/103"}', "program")
    assert value == -0.0970874 and ops[0].item == "equipment rents payable"
    prompt = answer_prompt(["page"], [("what is the total of equipment rents payable?", "103")], "and this change as a percent of that total?", [ops])
    assert "(used: equipment rents payable (2007) = 103)" in prompt


def test_bad_reply_is_abstain_not_crash():
    from twin.answer import parse_reply_value
    from twin.data import ABSTAIN

    assert parse_reply_value('{"operands": "oops", "expression": "1+1"}', "program")[0] == ABSTAIN
    assert parse_reply_value("no json here", "program")[0] == ABSTAIN


def test_operation_field_and_mismatch():
    from twin.contracts import ProgramReply, operation_mismatch
    from twin.answer import ANSWER_SYSTEM

    assert not operation_mismatch(ProgramReply(operation="difference", expression="15 - 19"))
    assert operation_mismatch(ProgramReply(operation="difference", expression="(15 - 19) / 19"))
    assert operation_mismatch(ProgramReply(operation="percent_change", expression="15 - 19"))
    assert ANSWER_SYSTEM["program"].index('"operation"') < ANSWER_SYSTEM["program"].index('"operands"')


def test_router_flags_abstain_and_ungrounded_only():
    from twin.contracts import Operand
    from twin.escalate import should_escalate

    page = ["Revenue 2009 1,018 2008 890"]
    ok = [Operand(item="rev", year="2009", value=1018.0)]
    bad = [Operand(item="rev", year="2009", value=1019.5)]
    assert not should_escalate(False, ok, page, set())
    assert should_escalate(True, [], page, set())
    assert should_escalate(False, bad, page, set())
    assert not should_escalate(False, bad, page, {1019.5})  # carried from an earlier answer
    assert not should_escalate(False, [Operand(item="r", value=10.18)], page, set())  # percent form


def test_escalation_prompt_shows_draft_only_when_there_is_one():
    from twin.escalate import escalation_prompt

    assert "FIRST ATTEMPT" in escalation_prompt("P", '{"x":1}')
    assert "could not answer" in escalation_prompt("P", None)


def test_diagnose_names_the_cause_in_order():
    from twin.contracts import Operand
    from twin.diagnose import diagnose

    base = dict(correct=False, pred=5.0, gold=9.0, in_prompt=True, operands=[Operand(item="x", value=5.0)],
                gold_page_text="total 9 and 5", other_page_texts=["other 77"], earlier_wrong=False)
    assert diagnose(**{**base, "correct": True})[0] == "correct"
    assert diagnose(**{**base, "earlier_wrong": True})[0] == "cascade"
    assert diagnose(**{**base, "in_prompt": False})[0] == "retrieval_miss"
    from twin.data import ABSTAIN
    assert diagnose(**{**base, "pred": ABSTAIN})[0] == "abstained"
    assert diagnose(**{**base, "pred": -9.0})[0] == "sign_flipped"
    assert diagnose(**{**base, "pred": 0.25, "gold": 4.0})[0] == "ratio_inverted"
    assert diagnose(**{**base, "operands": [Operand(item="x", value=77.0)]})[0] == "wrong_page"
    assert diagnose(**{**base, "operands": [Operand(item="x", value=123.0)]})[0] == "operand_not_on_page"
    assert diagnose(**base)[0] == "wrong_cell_or_operation"
