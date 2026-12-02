"""Tests for the per-question run tracer."""

from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch

import pytest

from aieng.advanced_rag.tracing import langfuse as langfuse_module
from aieng.advanced_rag.tracing import run_tracer as run_tracer_module
from aieng.advanced_rag.tracing.run_tracer import RunTracer


@pytest.fixture
def fake_langfuse(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Credentials set, the bootstrap stubbed, and a fake ``langfuse`` SDK."""
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "public")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "secret")
    # The bootstrap is process-wide; stub it so no real integration registers.
    monkeypatch.setattr(langfuse_module, "init_langfuse_tracing", lambda: None)
    monkeypatch.setattr(run_tracer_module, "init_langfuse_tracing", lambda: None)
    sdk = MagicMock()
    client = sdk.get_client.return_value
    client.get_current_trace_id.return_value = "trace-123"
    client.get_trace_url.return_value = (
        "https://langfuse.test/project/p1/traces/trace-123"
    )
    with patch.dict(sys.modules, {"langfuse": sdk}):
        yield sdk


def test_each_question_is_its_own_trace_in_the_run_session(
    fake_langfuse: MagicMock,
) -> None:
    tracer = RunTracer(
        "fintrac-test/dense",
        tags=["ri2"],
        metadata={"method": "dense"},
        session_id="run-1",
    )

    with tracer.question(
        "q-1", question="Who?", tags=["single-doc"], metadata={"category": "single-doc"}
    ):
        pass

    client = fake_langfuse.get_client.return_value
    client.start_as_current_observation.assert_called_once_with(
        name="fintrac-test/dense/q-1", as_type="agent"
    )
    fake_langfuse.propagate_attributes.assert_called_once_with(
        trace_name="fintrac-test/dense/q-1",
        tags=["ri2", "single-doc"],
        metadata={"method": "dense", "category": "single-doc", "query_id": "q-1"},
        user_id=None,
        session_id="run-1",
    )


def test_output_and_error_land_on_the_root_observation(
    fake_langfuse: MagicMock,
) -> None:
    tracer = RunTracer("run")

    with tracer.question("q-1", question="Who?") as traced:
        traced.record({"answer": "", "abstained": True}, error="timeout")

    fake_langfuse.get_client.return_value.update_current_span.assert_called_once_with(
        input={"question": "Who?"},
        output={"answer": "", "abstained": True},
        level="ERROR",
        status_message="timeout",
    )


def test_scores_are_sent_once_the_trace_has_an_id(fake_langfuse: MagicMock) -> None:
    tracer = RunTracer("run", session_id="run-1")

    with tracer.question("q-1") as traced:
        traced.score({"token_f1": 0.5}, comment="answered")
        traced.score({"abstained": False})
        assert traced.trace_id is None

    assert traced.trace_id == "trace-123"
    assert traced.scores_sent == 2
    client = fake_langfuse.get_client.return_value
    sent = {
        call.kwargs["name"]: call.kwargs["value"]
        for call in client.create_score.call_args_list
    }
    assert sent == {"token_f1": 0.5, "abstained": 0.0}
    assert all(
        call.kwargs["trace_id"] == "trace-123"
        for call in client.create_score.call_args_list
    )
    assert tracer.session_url == "https://langfuse.test/project/p1/sessions/run-1"


def test_default_session_is_named_after_the_run(fake_langfuse: MagicMock) -> None:
    tracer = RunTracer("fintrac-test/dense")
    assert tracer.session_id.startswith("fintrac-test-dense-")
    assert tracer.session_url is None


def test_a_run_without_credentials_is_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A notebook calls the tracer unconditionally, so it may not raise or send
    # anything for a participant with no Langfuse project.
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    sdk = MagicMock()
    with patch.dict(sys.modules, {"langfuse": sdk}):
        tracer = RunTracer("run")
        with tracer.question("q-1", question="Who?") as traced:
            traced.record({"answer": "x", "abstained": False})
            traced.score({"token_f1": 1.0})

    assert not tracer.enabled
    assert traced.trace_id is None
    assert traced.scores_sent == 0
    assert tracer.session_url is None
    sdk.get_client.assert_not_called()
