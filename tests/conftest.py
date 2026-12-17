from __future__ import annotations

from pathlib import Path

import pytest

from app.core.config import PipelineConfig, Settings
from app.ingestion.knowledge_base import KnowledgeBase
from app.retrieval.retriever import Retriever
from app.schemas.documents import Chunk, RetrievedChunk
from app.tracking.tracer import Tracer
from tests.fakes import FakeEmbedder, FakeReranker

DOCS = {
    "aq310.md": "# AQ-310 Datasheet\n\nThe AQ-310 measures ozone. The battery of the AQ-310 lasts "
    "18 months. The AQ-310 carries a warranty of 3 years.",
    "aq350.txt": "The AQ-350 measures ozone and nitrogen dioxide. The battery of the AQ-350 lasts "
    "14 months. The AQ-350 carries a warranty of 4 years.",
    "leave.txt": "Every new parent receives 20 weeks of fully paid parental leave. Annual leave "
    "is 27 days per year. The policy owner is Lena Moreau.",
}


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep a developer's real keys and .env file out of the tests."""
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    monkeypatch.setitem(Settings.model_config, "env_file", None)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(storage_dir=tmp_path / "storage", reports_dir=tmp_path / "reports")


@pytest.fixture
def tracer(settings: Settings) -> Tracer:
    return Tracer(settings)


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def retriever(embedder: FakeEmbedder, tracer: Tracer) -> Retriever:
    return Retriever(embedder, FakeReranker(), tracer)


@pytest.fixture
def config() -> PipelineConfig:
    return PipelineConfig(chunk_size=128, chunk_overlap=10, top_k=3)


@pytest.fixture
def kb(tmp_path: Path, embedder: FakeEmbedder) -> KnowledgeBase:
    return KnowledgeBase(tmp_path / "kb", embedder)


@pytest.fixture
def loaded_kb(kb: KnowledgeBase, config: PipelineConfig) -> KnowledgeBase:
    for name, text in DOCS.items():
        kb.store.add(name, text.encode())
    kb.ingest(config.index)
    return kb


def make_context(text: str, rank: int = 1, name: str = "doc.txt") -> RetrievedChunk:
    chunk = Chunk(
        chunk_id=f"c{rank}", document_id=f"d{rank}", document_name=name, ordinal=0, text=text
    )
    return RetrievedChunk(chunk=chunk, score=1.0, rank=rank)
