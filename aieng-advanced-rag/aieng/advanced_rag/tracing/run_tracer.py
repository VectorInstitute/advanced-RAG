"""Trace an evaluation run in Langfuse, one trace per question.

:func:`~aieng.advanced_rag.tracing.langfuse.langfuse_trace` groups one block of
work into one trace. An evaluation run is many questions, and a single trace for
all of them can only be read as a whole. :class:`RunTracer` opens one trace per
question instead and groups a run's traces into a Langfuse session, so each
question can be filtered, compared across methods, and scored on its own:

    from aieng.advanced_rag.tracing import RunTracer

    tracer = RunTracer("fintrac-test/dense", tags=["ri2"])
    for q in questions:
        with tracer.question(q.question_id, question=q.question) as traced:
            row = answer(q)
            traced.record({"answer": row["answer"], "abstained": row["abstained"]})
            traced.score({"token_f1": 0.8, "abstained": False})
    print(tracer.session_url)

Every model call made inside the ``with`` block, through LiteLLM, nests under
that question's trace, including calls made from ``asyncio`` tasks and from
``asyncio.to_thread`` workers, which copy the block's context.

Each trace follows the convention :mod:`~aieng.advanced_rag.tracing.projection`
reads back: ``query_id`` in the metadata, and an output carrying ``abstained``
when the caller records one.

Like the rest of the subpackage, all of it does nothing without
``LANGFUSE_PUBLIC_KEY`` and ``LANGFUSE_SECRET_KEY``, so a run without a
Langfuse project is unchanged.
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from .langfuse import (
    _langfuse_credentials_present,
    init_langfuse_tracing,
    langfuse_trace,
)
from .scores import record_scores


@dataclass
class QuestionTrace:
    """The handle :meth:`RunTracer.question` yields for one question.

    Call :meth:`record` and :meth:`score` inside the ``with`` block. The trace
    identifiers are filled in once the block exits.

    Attributes
    ----------
    question_id : str
        The question this trace describes.
    question : str or None
        The question text, shown as the trace's input.
    trace_id : str or None
        The Langfuse trace identifier, set after the block exits. None when
        nothing was traced.
    trace_url : str or None
        A link to the trace in the Langfuse UI, set after the block exits.
    scores_sent : int
        How many scores reached Langfuse, set after the block exits.
    """

    question_id: str
    question: str | None = None
    trace_id: str | None = None
    trace_url: str | None = None
    scores_sent: int = 0
    _output: dict[str, Any] | None = field(default=None, repr=False)
    _error: str | None = field(default=None, repr=False)
    _scores: dict[str, float | bool] = field(default_factory=dict, repr=False)
    _comment: str | None = field(default=None, repr=False)

    def record(self, output: Mapping[str, Any], *, error: str | None = None) -> None:
        """Set what the question produced, shown as the trace's output.

        Parameters
        ----------
        output : mapping
            The answer and whatever explains it, such as the citations and the
            reason the method stopped. Include a boolean ``abstained`` for
            :func:`~aieng.advanced_rag.tracing.projection.project_traces` to
            read the abstention back.
        error : str, optional
            A failure message. The trace is then marked as an error, which
            Langfuse can filter on.
        """
        self._output = dict(output)
        self._error = error

    def score(
        self, scores: Mapping[str, float | bool], *, comment: str | None = None
    ) -> None:
        """Queue named scores for this question's trace.

        The scores are sent when the block exits, because a trace has no
        identifier to attach them to until it closes. Calling this again adds
        to the scores already queued.

        Parameters
        ----------
        scores : mapping
            Score name to value. A bool is sent as 1.0 or 0.0.
        comment : str, optional
            Free text stored with every score, such as the stop reason.
        """
        self._scores.update(scores)
        if comment is not None:
            self._comment = comment


class RunTracer:
    """One Langfuse session per run, with one trace per question in it.

    Parameters
    ----------
    name : str
        The run's name, such as ``"fintrac-test/dense"``. Each question's trace
        is named ``<name>/<question_id>``.
    tags : sequence of str, optional
        Tags on every trace in the run, for filtering in Langfuse.
    metadata : mapping, optional
        Metadata on every trace in the run. Langfuse turns each value into a
        string and refuses values over 200 characters, so keep them short and
        flat.
    session_id : str, optional
        The Langfuse session that groups the run's traces. By default the
        name with ``/`` replaced by ``-``, plus the start time.

    Notes
    -----
    Creating a tracer calls
    :func:`~aieng.advanced_rag.tracing.langfuse.init_langfuse_tracing`, so model
    calls are captured from the first question on.
    """

    def __init__(
        self,
        name: str,
        *,
        tags: Sequence[str] = (),
        metadata: Mapping[str, Any] | None = None,
        session_id: str | None = None,
    ) -> None:
        init_langfuse_tracing()
        self.name = name
        self.tags = list(tags)
        self.metadata = dict(metadata or {})
        self.session_id = (
            session_id or f"{name.replace('/', '-')}-{time.strftime('%Y%m%d-%H%M%S')}"
        )
        self._first_trace_url: str | None = None

    @property
    def enabled(self) -> bool:
        """Whether Langfuse credentials are present, so traces are sent."""
        return _langfuse_credentials_present()

    @property
    def session_url(self) -> str | None:
        """A link to the run's session in Langfuse, once a question has been traced."""
        if self._first_trace_url is None:
            return None
        # A trace link ends in /traces/<id>; the session view sits beside it.
        project_url = self._first_trace_url.rsplit("/traces/", 1)[0]
        return f"{project_url}/sessions/{self.session_id}"

    @contextmanager
    def question(
        self,
        question_id: str,
        *,
        question: str | None = None,
        tags: Sequence[str] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> Iterator[QuestionTrace]:
        """Trace one question.

        Parameters
        ----------
        question_id : str
            The question's identifier. It names the trace and is stored as
            ``query_id`` in the metadata.
        question : str, optional
            The question text, shown as the trace's input.
        tags : sequence of str, optional
            Tags for this question only, added to the run's tags.
        metadata : mapping, optional
            Metadata for this question only, such as its category, added to
            the run's metadata.

        Yields
        ------
        QuestionTrace
            The handle to record the output and queue scores on.
        """
        handle = QuestionTrace(question_id, question)
        with langfuse_trace(
            f"{self.name}/{question_id}",
            tags=[*self.tags, *tags],
            metadata={**self.metadata, **(metadata or {}), "query_id": question_id},
            session_id=self.session_id,
        ) as traced:
            try:
                yield handle
            finally:
                # Still inside the trace, so the question's root observation is
                # the current span. Langfuse shows its input and output as the
                # trace's own.
                self._write_io(handle)
        handle.trace_id = traced.trace_id
        handle.trace_url = traced.trace_url
        if traced.trace_url and self._first_trace_url is None:
            self._first_trace_url = traced.trace_url
        handle.scores_sent = record_scores(
            traced.trace_id, handle._scores, comment=handle._comment
        )

    def _write_io(self, handle: QuestionTrace) -> None:
        """Set the question and its output on the current root observation."""
        if not self.enabled:
            return
        try:
            from langfuse import get_client  # noqa: PLC0415 - optional tracing extra
        except ImportError:
            return
        get_client().update_current_span(
            input={"question": handle.question}
            if handle.question is not None
            else None,
            output=handle._output,
            level="ERROR" if handle._error else None,
            status_message=handle._error,
        )


__all__ = ["QuestionTrace", "RunTracer"]
