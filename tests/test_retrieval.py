from __future__ import annotations

import numpy as np
import pytest

from app.core.config import PipelineConfig, RetrievalMode
from app.core.exceptions import ConfigurationError
from app.ingestion.knowledge_base import KnowledgeBase
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.index import SearchIndex
from app.retrieval.retriever import Retriever
from app.schemas.documents import Chunk


def chunk(n: int, text: str = "text") -> Chunk:
    return Chunk(chunk_id=f"c{n}", document_id=f"d{n}", document_name="x", ordinal=0, text=text)


def test_rrf_matches_the_formula():
    fused = dict(
        reciprocal_rank_fusion(
            {"bm25": ["a", "b"], "vector": ["b", "c"]}, {"bm25": 1, "vector": 2}, k=10
        )
    )
    assert fused == pytest.approx({"a": 1 / 11, "b": 1 / 12 + 2 / 11, "c": 2 / 12})


def test_rrf_prefers_agreement_and_honours_zero_weight():
    rankings = {"bm25": ["a", "b"], "vector": ["c", "b"]}
    assert reciprocal_rank_fusion(rankings, {"bm25": 1, "vector": 1})[0][0] == "b"
    only_vector = reciprocal_rank_fusion(rankings, {"bm25": 0, "vector": 1})
    assert [item for item, _ in only_vector] == ["c", "b"]


def test_rrf_breaks_ties_reproducibly_and_rejects_bad_input():
    assert [i for i, _ in reciprocal_rank_fusion({"x": ["b"], "y": ["a"]}, {})] == ["a", "b"]
    with pytest.raises(ValueError, match="k must"):
        reciprocal_rank_fusion({}, {}, k=0)
    with pytest.raises(ValueError, match="negative"):
        reciprocal_rank_fusion({"x": ["a"]}, {"x": -1})


def test_faiss_returns_cosine_similarity(tmp_path):
    index = SearchIndex(tmp_path)
    index.add([chunk(0), chunk(1), chunk(2)], np.array([[10, 0], [1, 1], [0, 5]], dtype=float))
    hits = index.search_vector(np.array([2.0, 0.0]), 3)
    assert [c.chunk_id for c, _ in hits] == ["c0", "c1", "c2"]
    assert [s for _, s in hits] == pytest.approx([1, 2**-0.5, 0], abs=1e-6)


def test_index_persists_and_supports_delete_then_add(tmp_path):
    index = SearchIndex(tmp_path)
    index.add([chunk(0, "alpha"), chunk(1, "beta"), chunk(2, "gamma")], np.eye(3))
    assert index.remove_documents({"d1"}) == 1
    index.add([chunk(3, "delta")], np.array([[0, 1, 0]]))
    reopened = SearchIndex(tmp_path)
    assert len(reopened) == 3
    assert reopened.search_vector(np.array([0, 1, 0]), 1)[0][0].chunk_id == "c3"
    assert reopened.search_bm25("beta", 5) == []
    assert reopened.search_bm25("delta", 5)[0][0].chunk_id == "c3"


def test_index_discards_inconsistent_files(tmp_path):
    index = SearchIndex(tmp_path)
    index.add([chunk(0)], np.eye(2)[:1])
    (tmp_path / "chunks.json").write_text("[]", encoding="utf-8")
    assert len(SearchIndex(tmp_path)) == 0


def test_index_rejects_other_dimensions(tmp_path):
    index = SearchIndex(tmp_path)
    index.add([chunk(0)], np.eye(2)[:1])
    with pytest.raises(ValueError, match="dimension"):
        index.add([chunk(1)], np.eye(3)[:1])
    with pytest.raises(ValueError, match="dimension"):
        index.search_vector(np.ones(3), 1)


def test_empty_index_returns_nothing(tmp_path):
    index = SearchIndex(tmp_path)
    assert index.search_vector(np.ones(2), 3) == [] == index.search_bm25("anything", 3)


def test_bm25_finds_exact_identifiers(loaded_kb: KnowledgeBase, config: PipelineConfig):
    hits = loaded_kb.index(config.index).search_bm25("AQ-350 battery", 3)
    assert hits[0][0].document_name == "aq350.txt"
    assert all(score > 0 for _, score in hits)


def test_bm25_ignores_queries_without_known_terms(loaded_kb: KnowledgeBase, config):
    index = loaded_kb.index(config.index)
    assert index.search_bm25("zebra xylophone", 3) == [] == index.search_bm25("the of and", 3)


@pytest.mark.parametrize("mode", list(RetrievalMode))
@pytest.mark.parametrize("rerank", [False, True])
def test_every_mode_finds_the_relevant_chunk(loaded_kb, retriever, config, mode, rerank):
    cfg = config.model_copy(update={"mode": mode, "rerank": rerank})
    chunks, latency = retriever.retrieve(
        loaded_kb.index(cfg.index), "How many weeks of parental leave?", cfg
    )
    assert chunks[0].chunk.document_name == "leave.txt"
    assert [c.rank for c in chunks] == list(range(1, len(chunks) + 1))
    assert (chunks[0].bm25_rank is not None) == (mode is not RetrievalMode.VECTOR)
    assert (chunks[0].vector_rank is not None) == (mode is not RetrievalMode.BM25)
    assert (chunks[0].rerank_score is not None) == rerank
    assert latency > 0


def test_top_k_is_a_prefix_of_the_ranking(loaded_kb, retriever, config):
    """The experiment sweep evaluates one ranking at several cut-offs and relies on this."""
    index = loaded_kb.index(config.index)
    ranked = retriever.rank(index, "AQ-310 warranty", config)
    for k in (1, 2, 3):
        chunks, _ = retriever.retrieve(
            index, "AQ-310 warranty", config.model_copy(update={"top_k": k})
        )
        assert chunks == ranked[:k]


def test_reranking_without_a_reranker_is_an_error(loaded_kb, embedder, tracer, config):
    cfg = config.model_copy(update={"rerank": True})
    with pytest.raises(ConfigurationError):
        Retriever(embedder, None, tracer).rank(loaded_kb.index(cfg.index), "question", cfg)


@pytest.mark.parametrize(
    "changes",
    [
        {"top_k": 30, "candidate_k": 20},
        {"mode": "hybrid", "bm25_weight": 0, "vector_weight": 0},
        {"top_k": 0},
        {"unknown": 1},
    ],
)
def test_invalid_pipeline_configuration(changes):
    with pytest.raises(ValueError):
        PipelineConfig(**changes)
