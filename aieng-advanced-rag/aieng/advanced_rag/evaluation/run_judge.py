"""Judge an evaluation run's answers with a model, one question at a time.

Token overlap scores an answer by its words, so a correct answer phrased
differently from the reference scores low, and a wrong answer that repeats the
reference's words scores high. :class:`RunJudge` asks a model instead, using the
harness's own :func:`~aieng.advanced_rag.evaluation.answers.judge_answer`, and
turns each verdict into named scores a
:class:`~aieng.advanced_rag.tracing.RunTracer` question can carry:

    from aieng.advanced_rag.evaluation.run_judge import RunJudge

    judge = RunJudge(complete, passages={p.passage_id: p.text for p in passages})
    with tracer.question(q.question_id, question=q.question) as traced:
        row = answer(q)
        verdict = judge.judge(
            q.question_id, q.question, row["answer"], q.answers, row["generation_ids"]
        )
        traced.score(RunJudge.scores(verdict))

The judge runs on your side with the completion function you pass, so no model
key is given to Langfuse. With a cached completion function a rerun repeats no
judge calls, and the verdicts are stable for a temperature-0 judge.
"""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ..graphrag.evidence import Evidence
from ..provenance import Provenance
from .answers import JUDGE_PROMPT, AnswerJudgement, judge_answer


#: The score names :meth:`RunJudge.scores` returns, prefixed so they sit apart
#: from the token-overlap scores in Langfuse.
JUDGE_SCORES = ("judge_correct", "judge_grounded", "judge_abstained")


class RunJudge:
    """A model judge for every answer in a run.

    Each answer is judged on three things, separately: whether it says what the
    reference says, whether the evidence the generator was given supports it,
    and whether it declined to answer.

    Parameters
    ----------
    complete : callable
        Takes a prompt and returns the judge model's reply. Supply a cached,
        metered client, such as the run's ``CachedProxyCompletion`` for the
        judging model.
    passages : mapping
        Passage identifier to the text the generator saw, used to show the
        judge the evidence behind an answer.
    model : str, optional
        The judge model's name, recorded by :meth:`spec`.
    template : str, optional
        The judge prompt, as for
        :func:`~aieng.advanced_rag.evaluation.answers.judge_answer`.
    max_chars : int or None, optional
        Truncation applied to each evidence passage in the prompt.
    """

    def __init__(
        self,
        complete: Callable[[str], str],
        passages: Mapping[str, str],
        *,
        model: str | None = None,
        template: str = JUDGE_PROMPT,
        max_chars: int | None = 1200,
    ) -> None:
        self.complete = complete
        self.passages = passages
        self.model = model
        self.template = template
        self.max_chars = max_chars

    def spec(self) -> dict[str, Any]:
        """Return what identifies this judge, for a run's configuration.

        A report whose records were judged by one model or prompt should not
        resume under another, so a run puts this in the configuration it
        checks on resume.
        """
        return {
            "model": self.model,
            "prompt_sha256": hashlib.sha256(self.template.encode()).hexdigest(),
            "max_chars": self.max_chars,
        }

    def judge(
        self,
        question_id: str,
        question: str,
        answer: str,
        references: Sequence[str],
        evidence_ids: Sequence[str],
    ) -> AnswerJudgement | None:
        """Judge one answer.

        Parameters
        ----------
        question_id : str
            The question's identifier.
        question : str
            The question asked.
        answer : str
            The system's answer. An abstention is judged like any other answer.
        references : sequence of str
            Accepted answers. The first is the reference and the rest are shown
            as aliases.
        evidence_ids : sequence of str
            The passages the generator was given, in order. An identifier
            missing from ``passages`` is skipped.

        Returns
        -------
        AnswerJudgement or None
            The verdict, or None when the judge's reply held no readable JSON.
            A spend limit or a stopped run still raises.
        """
        evidence = [
            Evidence(
                text=self.passages[pid],
                provenance=Provenance(doc_id=pid, chunk_id=pid),
                retriever="generation",
            )
            for pid in evidence_ids
            if pid in self.passages
        ]
        try:
            return judge_answer(
                question_id,
                question,
                answer,
                _reference(references),
                evidence,
                self.complete,
                self.max_chars,
                template=self.template,
            )
        except ValueError:
            # A malformed reply loses this verdict only; the run keeps going.
            return None

    async def ajudge(
        self,
        question_id: str,
        question: str,
        answer: str,
        references: Sequence[str],
        evidence_ids: Sequence[str],
    ) -> AnswerJudgement | None:
        """Run :meth:`judge` in a worker thread, for an ``asyncio`` run.

        The thread copies the caller's context, so the judge call nests under
        the question's Langfuse trace.
        """
        return await asyncio.to_thread(
            self.judge, question_id, question, answer, references, evidence_ids
        )

    @staticmethod
    def scores(verdict: AnswerJudgement | None) -> dict[str, bool]:
        """Return the verdict as named scores, or none when there is no verdict.

        Parameters
        ----------
        verdict : AnswerJudgement or None
            What :meth:`judge` returned.

        Returns
        -------
        dict
            ``judge_correct``, ``judge_grounded``, and ``judge_abstained``, or
            an empty dict, so a missing verdict sends nothing rather than zeros.
        """
        if verdict is None:
            return {}
        return {
            "judge_correct": verdict.correct,
            "judge_grounded": verdict.grounded,
            "judge_abstained": verdict.abstained,
        }


def _reference(references: Sequence[str]) -> str:
    """Render the accepted answers as one reference for the judge prompt."""
    if not references:
        return "(no reference answer)"
    first, *aliases = references
    return f"{first} (also accepted: {'; '.join(aliases)})" if aliases else first


__all__ = ["JUDGE_SCORES", "RunJudge"]
