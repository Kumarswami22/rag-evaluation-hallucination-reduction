"""Retrieval pipeline: candidates, fusion and optional reranking."""

from __future__ import annotations

import time

import numpy as np

from app.core.config import PipelineConfig, RetrievalMode
from app.core.exceptions import ConfigurationError
from app.embeddings.factory import Embedder
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.index import Hit, SearchIndex
from app.retrieval.reranker import Reranker
from app.schemas.documents import RetrievedChunk
from app.tracking.tracer import Tracer


class Retriever:
    def __init__(self, embedder: Embedder, reranker: Reranker | None, tracer: Tracer) -> None:
        self._embedder = embedder
        self._reranker = reranker
        self._tracer = tracer

    def retrieve(
        self, index: SearchIndex, query: str, config: PipelineConfig
    ) -> tuple[list[RetrievedChunk], float]:
        """Return the best ``top_k`` chunks and the elapsed milliseconds."""
        inputs = {"query": query, "config": config.model_dump(mode="json")}
        with self._tracer.span("retrieve", "retriever", inputs) as span:
            started = time.perf_counter()
            chunks = self.rank(index, query, config)[: config.top_k]
            latency_ms = (time.perf_counter() - started) * 1000
            documents = [
                {
                    "page_content": c.chunk.text,
                    "type": "Document",
                    "metadata": {"chunk_id": c.chunk.chunk_id, "score": c.score},
                }
                for c in chunks
            ]
            span.end({"documents": documents})
        return chunks, latency_ms

    def rank(
        self,
        index: SearchIndex,
        query: str,
        config: PipelineConfig,
        query_vector: np.ndarray | None = None,
    ) -> list[RetrievedChunk]:
        """Rank up to ``candidate_k`` chunks (more for hybrid, which merges two lists).

        The result does not depend on ``top_k``, so one ranking can be evaluated at every cut-off.
        """
        if config.rerank and self._reranker is None:
            raise ConfigurationError("This pipeline needs a reranker, but none is configured")

        bm25: list[Hit] = []
        vector: list[Hit] = []
        if config.mode in (RetrievalMode.BM25, RetrievalMode.HYBRID):
            bm25 = index.search_bm25(query, config.candidate_k)
        if config.mode in (RetrievalMode.VECTOR, RetrievalMode.HYBRID):
            if query_vector is None:
                query_vector = self._embedder.embed_query(query)
            vector = index.search_vector(query_vector, config.candidate_k)

        chunks = {c.chunk_id: c for c, _ in (*bm25, *vector)}
        bm25_ranks = {c.chunk_id: r for r, (c, _) in enumerate(bm25, start=1)}
        vector_ranks = {c.chunk_id: r for r, (c, _) in enumerate(vector, start=1)}

        if config.mode is RetrievalMode.HYBRID:
            ranked = reciprocal_rank_fusion(
                {"bm25": list(bm25_ranks), "vector": list(vector_ranks)},
                {"bm25": config.bm25_weight, "vector": config.vector_weight},
                config.rrf_k,
            )
        else:
            ranked = [(c.chunk_id, score) for c, score in (bm25 or vector)]

        rerank_scores: dict[str, float] = {}
        if config.rerank and self._reranker is not None and ranked:
            ids = [chunk_id for chunk_id, _ in ranked]
            scores = self._reranker.score(query, [chunks[i].text for i in ids])
            rerank_scores = dict(zip(ids, scores, strict=True))
            ranked = sorted(rerank_scores.items(), key=lambda pair: -pair[1])

        return [
            RetrievedChunk(
                chunk=chunks[chunk_id],
                score=score,
                rank=rank,
                bm25_rank=bm25_ranks.get(chunk_id),
                vector_rank=vector_ranks.get(chunk_id),
                rerank_score=rerank_scores.get(chunk_id),
            )
            for rank, (chunk_id, score) in enumerate(ranked, start=1)
        ]
