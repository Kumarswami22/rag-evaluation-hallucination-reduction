"""LangSmith tracing that becomes a no-op when disabled."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Literal

from langsmith import Client
from langsmith.run_helpers import trace, tracing_context

from app.core.config import Settings
from app.core.exceptions import ConfigurationError

logger = logging.getLogger(__name__)

RunType = Literal["chain", "llm", "retriever", "tool"]


class Span:
    """Handle for recording the outputs of one traced step."""

    def __init__(self, run: Any = None) -> None:
        self._run = run

    @property
    def run_id(self) -> str | None:
        return str(self._run.id) if self._run else None

    def end(self, outputs: dict[str, Any], usage: dict[str, int] | None = None) -> None:
        if self._run is None:
            return
        if usage:
            outputs = {**outputs, "usage_metadata": usage}
        self._run.end(outputs=outputs)


class Tracer:
    """Records pipeline steps, LLM calls and evaluation scores in LangSmith.

    Tracing is best effort: a LangSmith outage must never fail a user request. The client
    uploads in a background thread and errors in our own calls are logged.
    """

    def __init__(self, settings: Settings) -> None:
        self._client: Client | None = None
        self._project = settings.langsmith_project
        if settings.langsmith_tracing:
            if settings.langsmith_api_key is None:
                raise ConfigurationError("LANGSMITH_TRACING=true needs LANGSMITH_API_KEY")
            self._client = Client(
                api_url=settings.langsmith_endpoint,
                api_key=settings.langsmith_api_key.get_secret_value(),
            )

    @property
    def enabled(self) -> bool:
        return self._client is not None

    @contextmanager
    def span(
        self,
        name: str,
        run_type: RunType = "chain",
        inputs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[Span]:
        """Trace a step. Nested spans become child runs; exceptions are recorded and re-raised."""
        if self._client is None:
            yield Span()
            return
        with (
            tracing_context(enabled=True, client=self._client, project_name=self._project),
            trace(
                name,
                run_type=run_type,
                inputs=inputs or {},
                metadata=metadata or {},
                project_name=self._project,
                client=self._client,
            ) as run,
        ):
            yield Span(run)

    def score(self, run_id: str | None, scores: dict[str, float | None]) -> None:
        """Attach evaluation scores to a run so experiments can be compared in LangSmith."""
        if self._client is None or run_id is None:
            return
        for key, value in scores.items():
            if value is None:
                continue
            try:
                self._client.create_feedback(run_id, key=key, score=value)
            except Exception:
                logger.warning("langsmith_feedback_failed", extra={"metric": key}, exc_info=True)

    def flush(self) -> None:
        if self._client is not None:
            self._client.flush()
