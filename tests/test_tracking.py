from __future__ import annotations

from typing import Any

import pytest
from pydantic import SecretStr

from app.core.config import Settings
from app.tracking import tracer as tracing
from app.tracking.tracer import Tracer


class RecordingClient:
    """Receives what LangSmith's client would upload."""

    def __init__(self, **kwargs: Any) -> None:
        self.created: list[dict] = []
        self.updated: list[dict] = []
        self.feedback: list[tuple] = []
        self.tracing_mode = "langsmith"

    def create_run(self, **run: Any) -> None:
        self.created.append(run)

    def update_run(self, run_id: Any, **run: Any) -> None:
        self.updated.append({"id": run_id, **run})

    def create_feedback(self, run_id: str, key: str, score: float) -> None:
        if key == "broken":
            raise RuntimeError("LangSmith is down")
        self.feedback.append((run_id, key, score))

    def flush(self) -> None: ...


def test_disabled_tracer_does_nothing(tracer: Tracer):
    assert not tracer.enabled
    with tracer.span("step") as span:
        span.end({"x": 1})
    assert span.run_id is None
    tracer.score(span.run_id, {"a": 1.0})
    tracer.flush()


def test_enabled_tracer_nests_runs_and_records_scores(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(tracing, "Client", RecordingClient)
    tracer = Tracer(Settings(langsmith_tracing=True, langsmith_api_key=SecretStr("k")))
    client: Any = tracer._client
    with tracer.span("parent", inputs={"q": 1}) as parent:
        with tracer.span("child", "llm") as child:
            child.end({"content": "hi"}, {"input_tokens": 3, "output_tokens": 1, "total_tokens": 4})
        parent.end({"answer": "hi"})
    by_name = {r["name"]: r for r in client.created}
    assert str(by_name["child"]["parent_run_id"]) == parent.run_id
    assert by_name["child"]["run_type"] == "llm"
    outputs = {str(r["id"]): r["outputs"] for r in client.updated}
    assert outputs[child.run_id]["usage_metadata"]["total_tokens"] == 4

    tracer.score(parent.run_id, {"good": 0.5, "undefined": None, "broken": 1.0})
    assert client.feedback == [(parent.run_id, "good", 0.5)]


def test_errors_inside_a_span_are_not_swallowed(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(tracing, "Client", RecordingClient)
    tracer = Tracer(Settings(langsmith_tracing=True, langsmith_api_key=SecretStr("k")))
    with pytest.raises(ValueError, match="boom"), tracer.span("step"):
        raise ValueError("boom")
