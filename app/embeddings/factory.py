"""Embedding providers behind one small interface."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np
from google.genai import types as genai_types
from google.genai.errors import APIError

from app.core.config import Settings
from app.core.exceptions import ConfigurationError, ProviderError


class Embedder(Protocol):
    """Documents and queries are separate because many models encode them differently."""

    @property
    def name(self) -> str:
        """Provider and model. Part of the index key: vectors of two models never mix."""
        ...

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class GoogleEmbedder:
    """Google embedding models through LlamaIndex."""

    def __init__(self, settings: Settings) -> None:
        from llama_index.embeddings.google_genai import GoogleGenAIEmbedding

        if settings.google_api_key is None:
            raise ConfigurationError(
                "EMBEDDING_PROVIDER=google needs GOOGLE_API_KEY. "
                "Set it, or use EMBEDDING_PROVIDER=fastembed to embed locally."
            )
        self.name = f"google/{settings.embedding_model}"
        self._model = GoogleGenAIEmbedding(
            model_name=settings.embedding_model,
            api_key=settings.google_api_key.get_secret_value(),
            embed_batch_size=settings.embedding_batch_size,
            retries=settings.llm_max_retries,
            http_options=genai_types.HttpOptions(timeout=int(settings.llm_timeout_seconds * 1000)),
        )

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._call(self._model.get_text_embedding_batch, texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._call(self._model.get_query_embedding, text)

    def _call(self, function: Any, argument: Any) -> np.ndarray:
        try:
            return np.asarray(function(argument), dtype=np.float32)
        except APIError as exc:
            raise ProviderError(f"Embedding request to {self.name} failed: {exc}") from exc


class FastEmbedEmbedder:
    """Local ONNX embeddings. No API key; the model is downloaded once and cached."""

    def __init__(self, settings: Settings) -> None:
        from fastembed import TextEmbedding

        self.name = f"fastembed/{settings.embedding_model}"
        self._batch_size = settings.embedding_batch_size
        try:
            self._model = TextEmbedding(settings.embedding_model)
        except ValueError as exc:  # unknown model name
            raise ConfigurationError(str(exc)) from exc

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.array(list(self._model.passage_embed(texts, batch_size=self._batch_size)))

    def embed_query(self, text: str) -> np.ndarray:
        return np.asarray(next(iter(self._model.query_embed(text))))


def create_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "google":
        return GoogleEmbedder(settings)
    return FastEmbedEmbedder(settings)
