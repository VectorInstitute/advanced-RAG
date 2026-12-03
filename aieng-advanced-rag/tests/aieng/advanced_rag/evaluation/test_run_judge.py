"""Tests for the per-question run judge."""

from __future__ import annotations

import asyncio

import pytest

from aieng.advanced_rag.evaluation import JUDGE_SCORES, RunJudge
from aieng.advanced_rag.evaluation.answers import JUDGE_PROMPT
from aieng.advanced_rag.metering import RunStopped


VERDICT = (
    '{"correct": true, "grounded": false, "abstained": false, "reason": "Same entity."}'
)


class Recorder:
    """A completion function that remembers its prompts."""

    def __init__(self, reply: str = VERDICT) -> None:
        self.reply = reply
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.reply


def test_the_judge_sees_the_reference_aliases_and_the_generators_evidence() -> None:
    complete = Recorder()
    judge = RunJudge(complete, {"p1": "FINTRAC report text", "p2": "Other text"})

    verdict = judge.judge(
        "q1", "Who?", "Acme Ltd", ("Acme", "Acme Ltd"), ["p1", "missing"]
    )

    assert verdict is not None
    assert verdict.correct
    assert not verdict.grounded
    prompt = complete.prompts[0]
    assert "Acme (also accepted: Acme Ltd)" in prompt
    assert "FINTRAC report text" in prompt
    assert "Other text" not in prompt


def test_scores_are_named_for_langfuse_and_empty_without_a_verdict() -> None:
    judge = RunJudge(Recorder(), {})
    verdict = judge.judge("q1", "Who?", "Acme", ("Acme",), [])

    assert RunJudge.scores(verdict) == {
        "judge_correct": True,
        "judge_grounded": False,
        "judge_abstained": False,
    }
    assert tuple(RunJudge.scores(verdict)) == JUDGE_SCORES
    assert RunJudge.scores(None) == {}


def test_an_unreadable_reply_loses_only_that_verdict() -> None:
    judge = RunJudge(Recorder("I think it is correct."), {})
    assert judge.judge("q1", "Who?", "Acme", ("Acme",), []) is None


def test_a_stopped_run_still_raises() -> None:
    def stopped(prompt: str) -> str:
        raise RunStopped("spend limit")

    with pytest.raises(RunStopped):
        RunJudge(stopped, {}).judge("q1", "Who?", "Acme", ("Acme",), [])


def test_ajudge_matches_judge() -> None:
    judge = RunJudge(Recorder(), {"p1": "text"})
    verdict = asyncio.run(judge.ajudge("q1", "Who?", "Acme", ("Acme",), ["p1"]))
    assert verdict == judge.judge("q1", "Who?", "Acme", ("Acme",), ["p1"])


def test_spec_changes_with_the_model_and_the_prompt() -> None:
    base = RunJudge(Recorder(), {}, model="judge-a").spec()
    assert base["model"] == "judge-a"
    assert RunJudge(Recorder(), {}, model="judge-b").spec() != base
    assert (
        RunJudge(Recorder(), {}, model="judge-a", template=JUDGE_PROMPT + " ").spec()
        != base
    )
