"""Langfuse tracing for the digital-twin replay.

What lands in Langfuse for a run tagged e.g. "baseline":

* one SESSION per replayed conversation   ("baseline:Single_JKHY/2009/page_28.pdf-3")
* one TRACE per turn inside that session  ("baseline / turn 2")
    - span "rewrite"  (when --query rewrite): the model call that rewrote the question
    - retriever "search": query in, ranked pages out, gold page rank in metadata
    - the model call(s), as generations, with prompt, reply, tokens and cost
    - output: the parsed answer; scores: correct, correct_strict, page_found
* a session score "conversation_correct" (1 only if every turn was right)
* one extra TRACE "<tag> / summary" carrying every summary metric as a score

Every trace is tagged with the run tag and its settings, so in Langfuse you can
filter by tag and compare runs side by side.

Turned on automatically when LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are
set (the workspace loads them at start). Otherwise every call here does nothing,
so the code runs the same with or without Langfuse.

Note: a model reply served from our disk cache costs nothing and makes no API
call, so it shows in the trace as a span marked cached=true, not a generation.
"""

from __future__ import annotations

import os
from contextlib import contextmanager, nullcontext
from typing import Any


def enabled() -> bool:
    return bool(os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"))


class Tracer:
    """Thin wrapper so the replay code never has to check whether Langfuse is on."""

    def __init__(self, tag: str, settings: dict[str, Any], on: bool = True):
        self.tag = tag
        self.on = on and enabled()
        self.settings = {k: str(v) for k, v in settings.items()}
        self.tags = ["convfinqa-twin", tag] + [f"{k}={v}" for k, v in settings.items() if k in {"query", "answer", "method", "chunks", "model"}]
        self.client = None
        self.first_trace_id: str | None = None
        if self.on:
            from langfuse import get_client

            self.client = get_client()

    # -- per turn -------------------------------------------------------------
    @contextmanager
    def turn(self, conv_id: str, turn: int, question: str, is_null: bool):
        if not self.on:
            yield None
            return
        from langfuse import propagate_attributes

        with self.client.start_as_current_observation(
            name=f"{self.tag} / turn {turn}", as_type="agent", input={"question": question}
        ) as span:
            with propagate_attributes(
                trace_name=f"{self.tag} / turn {turn}",
                session_id=self.session(conv_id),
                tags=self.tags + (["unanswerable"] if is_null else []),
                metadata={**self.settings, "conversation": conv_id, "turn": str(turn)},
            ):
                if self.first_trace_id is None:
                    self.first_trace_id = self.client.get_current_trace_id()
                yield span

    def step(self, name: str, as_type: str = "span", **fields: Any):
        """A child observation (rewrite, search, ...). Returns a context manager."""
        if not self.on:
            return nullcontext(None)
        return self.client.start_as_current_observation(name=name, as_type=as_type, **fields)

    def finish_turn(self, span, record) -> None:
        if not self.on or span is None:
            return
        span.update(
            output={"answer": record.pred, "gold": record.gold},
            metadata={"gold_page": record.gold_page, "gold_page_rank": record.gold_page_rank},
        )
        trace_id = span.trace_id
        for name, value in (
            ("correct", record.correct),
            ("correct_strict", record.correct_strict),
            ("page_found", record.in_prompt),
        ):
            self.client.create_score(trace_id=trace_id, name=name, value=float(value), data_type="NUMERIC")

    # -- per conversation and per run ------------------------------------------
    def session(self, conv_id: str) -> str:
        return f"{self.tag}:{conv_id}"

    def finish_conversation(self, conv_id: str, records: list) -> None:
        if not self.on or not records or records[0].is_null:
            return
        self.client.create_score(
            session_id=self.session(conv_id),
            name="conversation_correct",
            value=float(all(r.correct for r in records)),
            data_type="NUMERIC",
        )

    def finish_run(self, summary: dict[str, Any]) -> str | None:
        """Log the run summary as its own trace with one score per metric; return a link."""
        if not self.on:
            return None
        from langfuse import propagate_attributes

        with self.client.start_as_current_observation(
            name=f"{self.tag} / summary", as_type="evaluator", output=summary
        ) as span:
            with propagate_attributes(trace_name=f"{self.tag} / summary", tags=self.tags + ["summary"],
                                      metadata=self.settings):
                trace_id = span.trace_id
        for name, value in summary.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                self.client.create_score(trace_id=trace_id, name=name, value=float(value), data_type="NUMERIC")
        self.client.flush()
        try:
            return self.client.get_trace_url(trace_id=trace_id)
        except Exception:  # noqa: BLE001 - a missing link must never fail a finished run
            return f"(trace id {trace_id})"
