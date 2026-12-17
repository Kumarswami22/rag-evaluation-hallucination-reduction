"""Document and chunk models."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class Page(BaseModel):
    """A unit of extracted text. ``number`` is None for formats without fixed pages."""

    text: str
    number: int | None = None


class ParsedDocument(BaseModel):
    pages: list[Page]
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentRecord(BaseModel):
    """Registry entry. ``document_id`` derives from content, so duplicates share an ID."""

    document_id: str
    name: str
    file_type: str
    size_bytes: int
    page_count: int | None = None
    content_sha256: str
    uploaded_at: datetime
    status: Literal["uploaded", "ingested"] = "uploaded"
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    chunk_id: str
    document_id: str
    document_name: str
    ordinal: int
    text: str
    page_number: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    """A chunk with its final score and the rank each retrieval stage gave it."""

    chunk: Chunk
    score: float
    rank: int
    bm25_rank: int | None = None
    vector_rank: int | None = None
    rerank_score: float | None = None


class UploadResponse(BaseModel):
    document: DocumentRecord
    duplicate: bool = Field(description="True if identical content was already uploaded")


class IngestRequest(BaseModel):
    document_ids: list[str] | None = Field(
        None, description="Documents to index. Omit to index everything not yet indexed."
    )


class IngestResponse(BaseModel):
    documents_indexed: int
    documents_skipped: int = Field(description="Already present in the index")
    chunks_added: int
    total_chunks: int
    duration_ms: float


class DocumentListResponse(BaseModel):
    documents: list[DocumentRecord]
    total: int


class DeleteResponse(BaseModel):
    document_id: str
    chunks_removed: int
