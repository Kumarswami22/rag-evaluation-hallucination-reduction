"""Optional second-stage reranking with a cross-encoder."""

from __future__ import annotations

from typing import Any, Protocol

from app.core.config import Settings
from app.core.exceptions import ConfigurationError


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]:
        """Relevance of each text to the query. Only the order is meaningful."""
        ...


class CrossEncoderReranker:
    """Local ONNX cross-encoder. The model loads on first use because most pipelines skip it.

    The default model reads at most 512 tokens per query and passage pair, so the tail of larger
    chunks does not influence the score.
    """

    def __init__(self, settings: Settings) -> None:
        self._model_name = settings.reranker_model
        self._model: Any = None

    def score(self, query: str, texts: list[str]) -> list[float]:
        if self._model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            try:
                self._model = TextCrossEncoder(self._model_name)
            except ValueError as exc:
                raise ConfigurationError(str(exc)) from exc
        return [float(s) for s in self._model.rerank(query, texts, batch_size=8)]
