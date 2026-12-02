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

MLflow tracing is a second, independent backend. It turns on when both
MLFLOW_TRACKING_URI and MLFLOW_EXPERIMENT_ID are set (no experiment is ever
created: the id must already exist). Each turn becomes one trace "<tag> / turn N"
with a search span, plus the model calls captured by mlflow.openai.autolog().
The conversation is the trace's session; the run tag and settings are trace tags;
"correct" and "page_found" are trace tags too. Needs `mlflow>=3.8` (not a default
dependency): `uv run --with 'mlflow>=3.18,<3.19' python ...`.

Note: a model reply served from our disk cache costs nothing and makes no API
call, so it shows in the trace as a span marked cached=true, not a generation.
"""

from __future__ import annotations

import os
from contextlib import ExitStack, contextmanager, nullcontext
from typing import Any


def enabled() -> bool:
    return bool(os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"))


def mlflow_enabled() -> bool:
    return bool(os.environ.get("MLFLOW_TRACKING_URI") and os.environ.get("MLFLOW_EXPERIMENT_ID"))


class _Obs:
    """One observation, written to whichever backends are on."""

    def __init__(self, lf=None, ml=None):
        self.lf, self.ml = lf, ml

    @property
    def trace_id(self):
        return self.lf.trace_id if self.lf is not None else None

    def update(self, output: Any = None, metadata: dict | None = None) -> None:
        if self.lf is not None:
            self.lf.update(output=output, metadata=metadata)
        if self.ml is not None:
            if output is not None:
                self.ml.set_outputs(output)
            if metadata:
                self.ml.set_attributes({k: str(v) for k, v in metadata.items()})


class Tracer:
    """Thin wrapper so the replay code never has to check whether tracing is on."""

    def __init__(self, tag: str, settings: dict[str, Any], on: bool = True):
        self.tag = tag
        self.lf = on and enabled()
        self.settings = {k: str(v) for k, v in settings.items()}
        self.tags = ["convfinqa-twin", tag] + [f"{k}={v}" for k, v in settings.items() if k in {"query", "answer", "method", "chunks", "model"}]
        self.client = None
        self.mlflow = None
        self.mlflow_url: str | None = None
        self.first_trace_id: str | None = None
        if self.lf:
            from langfuse import get_client

            self.client = get_client()
        if on and mlflow_enabled():
            self._start_mlflow()
        self.on = self.lf or self.mlflow is not None

    def _start_mlflow(self) -> None:
        # A busy server must not stall a run: short timeouts, few retries, bounded background retry.
        # setdefault, so a value already in the environment wins.
        for key, value in {
            "MLFLOW_HTTP_REQUEST_TIMEOUT": "10",  # seconds per request (default 120)
            "MLFLOW_HTTP_REQUEST_MAX_RETRIES": "2",  # default 7
            "MLFLOW_HTTP_REQUEST_BACKOFF_FACTOR": "1",
            "MLFLOW_ASYNC_TRACE_LOGGING_RETRY_TIMEOUT": "30",  # give up on a trace after 30 s (default 500)
        }.items():
            os.environ.setdefault(key, value)
        try:
            import mlflow

            uri, experiment_id = os.environ["MLFLOW_TRACKING_URI"], os.environ["MLFLOW_EXPERIMENT_ID"]
            mlflow.set_tracking_uri(uri)
            mlflow.set_experiment(experiment_id=experiment_id)  # by id: never creates an experiment
            mlflow.openai.autolog()  # model calls: prompt, reply, tokens
            self.mlflow = mlflow
            self.mlflow_url = f"{uri.rstrip('/')}/#/experiments/{experiment_id}/traces"
        except Exception as exc:  # noqa: BLE001 - tracing must never stop a run
            print(f"MLflow tracing off: {type(exc).__name__}: {exc}")

    # -- per turn -------------------------------------------------------------
    @contextmanager
    def turn(self, conv_id: str, turn: int, question: str, is_null: bool):
        if not self.on:
            yield None
            return
        name = f"{self.tag} / turn {turn}"
        with ExitStack() as stack:
            lf_span = ml_span = None
            if self.lf:
                from langfuse import propagate_attributes

                lf_span = stack.enter_context(
                    self.client.start_as_current_observation(name=name, as_type="agent", input={"question": question})
                )
                stack.enter_context(propagate_attributes(
                    trace_name=name,
                    session_id=self.session(conv_id),
                    tags=self.tags + (["unanswerable"] if is_null else []),
                    metadata={**self.settings, "conversation": conv_id, "turn": str(turn)},
                ))
                if self.first_trace_id is None:
                    self.first_trace_id = self.client.get_current_trace_id()
            if self.mlflow is not None:
                ml_span = stack.enter_context(self.mlflow.start_span(name=name, span_type="AGENT"))
                ml_span.set_inputs({"question": question})
                self.mlflow.update_current_trace(
                    tags={"run_tag": self.tag, **self.settings, **({"unanswerable": "true"} if is_null else {})},
                    metadata={"conversation": conv_id, "turn": str(turn)},
                    session_id=self.session(conv_id),
                )
            yield _Obs(lf_span, ml_span)

    @contextmanager
    def step(self, name: str, as_type: str = "span", **fields: Any):
        """A child observation (rewrite, search, ...). Yields None when tracing is off."""
        if not self.on:
            yield None
            return
        ml_type = {"retriever": "RETRIEVER"}.get(as_type, "CHAIN")
        with ExitStack() as stack:
            lf_obs = ml_obs = None
            if self.lf:
                lf_obs = stack.enter_context(
                    self.client.start_as_current_observation(name=name, as_type=as_type, **fields)
                )
            if self.mlflow is not None:
                ml_obs = stack.enter_context(self.mlflow.start_span(name=name, span_type=ml_type))
                if "input" in fields:
                    ml_obs.set_inputs(fields["input"])
            yield _Obs(lf_obs, ml_obs)

    def finish_turn(self, span, record) -> None:
        if not self.on or span is None:
            return
        span.update(
            output={"answer": record.pred, "gold": record.gold, "reply": record.raw_reply, "cause": record.cause,
                    "reason": record.reason, "pages_shown": list(record.pages_shown), "escalated": record.escalated},
            metadata={"gold_page": record.gold_page, "gold_page_rank": record.gold_page_rank},
        )
        if span.ml is not None:
            self.mlflow.update_current_trace(tags={
                "correct": str(bool(record.correct)).lower(),
                "page_found": str(bool(record.in_prompt)).lower(),
                **({"cause": record.cause} if record.cause else {}),
            })
        if span.lf is not None:
            for name, value in (
                ("correct", record.correct),
                ("correct_strict", record.correct_strict),
                ("page_found", record.in_prompt),
            ):
                self.client.create_score(trace_id=span.trace_id, name=name, value=float(value), data_type="NUMERIC")

    def log_run(self, summary: dict[str, Any], artifact: Any = None, dataset: Any = None,
                dataset_name: str = "convfinqa-dev", context: str = "evaluation") -> str | None:
        """Record the run in MLflow's runs table: settings as params, numbers as metrics, details as artifact.

        This is what makes runs comparable side by side in the UI. Returns the run's URL, or None.
        """
        if self.mlflow is None:
            return None
        try:
            params = {k: str(v) for k, v in {**self.settings, **summary}.items()
                      if not isinstance(v, (int, float)) or isinstance(v, bool) or k in {"n", "pages", "seed"}}
            metrics = {k: float(v) for k, v in summary.items()
                       if isinstance(v, (int, float)) and not isinstance(v, bool) and k not in {"n", "pages"}}
            with self.mlflow.start_run(run_name=summary.get("run_id", self.tag)) as run:
                self.mlflow.set_tags({"run_tag": self.tag, "convfinqa-twin": "true",
                                      "git_commit": self.settings.get("git_commit", "unknown")})
                self.mlflow.log_params({k: v[:500] for k, v in params.items()})
                self.mlflow.log_metrics(metrics)
                if dataset is not None:  # which questions this run was scored on, visible in the run's Datasets
                    try:
                        data = self.mlflow.data.from_pandas(dataset, name=dataset_name)
                        self.mlflow.log_input(data, context=context)
                    except Exception as exc:  # noqa: BLE001
                        print(f"MLflow dataset logging skipped: {type(exc).__name__}")
                if artifact is not None:
                    try:  # this server's artifact store can answer 500; params and metrics are already saved
                        self.mlflow.log_artifact(str(artifact))
                    except Exception as exc:  # noqa: BLE001
                        print(f"MLflow artifact upload skipped: {type(exc).__name__} (details stay in outputs/)")
                exp = run.info.experiment_id
                return f"{os.environ['MLFLOW_TRACKING_URI'].rstrip('/')}/#/experiments/{exp}/runs/{run.info.run_id}"
        except Exception as exc:  # noqa: BLE001 - logging must never fail a finished run
            print(f"MLflow run logging failed: {type(exc).__name__}: {exc}")
            return None

    # -- per conversation and per run ------------------------------------------
    def session(self, conv_id: str) -> str:
        return f"{self.tag}:{conv_id}"

    def finish_conversation(self, conv_id: str, records: list) -> None:
        if not self.lf or not records or records[0].is_null:
            return
        self.client.create_score(
            session_id=self.session(conv_id),
            name="conversation_correct",
            value=float(all(r.correct for r in records)),
            data_type="NUMERIC",
        )

    def finish_run(self, summary: dict[str, Any]) -> str | None:
        """Log the run summary as its own trace; return a Langfuse link if there is one."""
        if not self.on:
            return None
        if self.mlflow is not None:
            try:
                with self.mlflow.start_span(name=f"{self.tag} / summary", span_type="EVALUATOR") as span:
                    span.set_inputs(self.settings)
                    span.set_outputs(summary)
                    self.mlflow.update_current_trace(tags={"run_tag": self.tag, "summary": "true", **self.settings})
                self.mlflow.flush_trace_async_logging()
            except Exception as exc:  # noqa: BLE001
                print(f"MLflow summary trace failed: {type(exc).__name__}: {exc}")
        if not self.lf:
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
