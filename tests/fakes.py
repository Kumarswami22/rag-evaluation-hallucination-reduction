"""Deterministic stand-ins for paid or slow models. Used by tests only."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from typing import Any

import numpy as np

from app.core.text import tokenize


class FakeEmbedder:
    """Bag-of-words hashing: texts that share words get similar vectors."""

    name = "fake/hash-256"

    def __init__(self) -> None:
        self.embedded: list[str] = []

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        self.embedded.extend(texts)
        return np.stack([self._vector(t) for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._vector(text)

    @staticmethod
    def _vector(text: str) -> np.ndarray:
        vector = np.zeros(256, dtype=np.float32)
        for token in tokenize(text):
            vector[int(hashlib.md5(token.encode()).hexdigest(), 16) % 256] += 1
        return vector + 1e-6


class FakeReranker:
    """Scores a text by the number of query words it contains."""

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [float(len(set(tokenize(query)) & set(tokenize(t)))) for t in texts]


class FakeChatModel:
    """Replies from scripted functions and records every prompt."""

    name = "fake/chat"

    def __init__(
        self,
        reply: str | Callable[[str], str] = "",
        structured: dict[str, Any] | Callable[[str, type], Any] | None = None,
    ) -> None:
        self._reply = reply
        self._structured = structured or {}
        self.prompts: list[str] = []

    def complete(self, prompt: str, system: str | None = None) -> str:
        self.prompts.append(prompt)
        return self._reply(prompt) if callable(self._reply) else self._reply

    def complete_structured(self, prompt: str, schema: type, system: str | None = None) -> Any:
        self.prompts.append(prompt)
        if callable(self._structured):
            payload = self._structured(prompt, schema)
        else:
            payload = self._structured[schema.__name__]
        if isinstance(payload, Exception):
            raise payload
        return schema.model_validate(payload)
