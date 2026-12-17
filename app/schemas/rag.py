"""Query request and response models."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from app.core.config import PipelineConfig, RetrievalMode
from app.generation.llm import Usage
from app.schemas.documents import RetrievedChunk
from app.schemas.hallucination import HallucinationReport


class Citation(BaseModel):
    """A source the answer cites, traceable to a document, page and chunk."""

    marker: int = Field(description="Number used in the answer, as in [1]")
    chunk_id: str
    document_id: str
    document_name: str
    page_number: int | None = None
    text: str


class RagAnswer(BaseModel):
    question: str
    answer: str
    abstained: bool = Field(description="True if the evidence was insufficient to answer")
    citations: list[Citation]
    invalid_citations: list[int] = Field(
        default_factory=list, description="Cited numbers that match no supplied source"
    )
    contexts: list[RetrievedChunk]
    retrieval_latency_ms: float
    generation_latency_ms: float
    usage: Usage


class PipelineOverrides(BaseModel):
    """Per-request changes to the active pipeline. Chunking is fixed by the index."""

    model_config = ConfigDict(extra="forbid")

    top_k: int | None = Field(None, ge=1, le=50)
    mode: RetrievalMode | None = None
    bm25_weight: float | None = Field(None, ge=0)
    vector_weight: float | None = Field(None, ge=0)
    rrf_k: int | None = Field(None, ge=1)
    rerank: bool | None = None

    def apply(self, config: PipelineConfig) -> PipelineConfig:
        changes = self.model_dump(exclude_none=True)
        candidate_k = max(config.candidate_k, changes.get("top_k", 0))
        return PipelineConfig(**{**config.model_dump(), **changes, "candidate_k": candidate_k})


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=3, max_length=2000)
    overrides: PipelineOverrides = Field(default_factory=PipelineOverrides)
    check_hallucination: bool = Field(True, description="Verify every claim against the sources")


class QueryResponse(RagAnswer):
    flagged: bool = Field(description="True if the answer should not be trusted as it stands")
    hallucination: HallucinationReport | None = None
