from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, File, Response, UploadFile, status

from app.api.dependencies import ServicesDep, run_with_timeout
from app.core.exceptions import DocumentError, DocumentTooLargeError
from app.schemas.documents import (
    DeleteResponse,
    DocumentListResponse,
    IngestRequest,
    IngestResponse,
    UploadResponse,
)

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("/upload", response_model=UploadResponse, status_code=status.HTTP_201_CREATED)
async def upload(
    services: ServicesDep,
    response: Response,
    file: Annotated[UploadFile, File(description="PDF, DOCX, Markdown or plain text")],
) -> UploadResponse:
    """Store and parse a document. Returns 200 instead of 201 if the content already exists."""
    limit = services.settings.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise DocumentTooLargeError(f"The limit is {services.settings.max_upload_mb} MB")
    if not file.filename:
        raise DocumentError("The upload has no file name")
    name = file.filename
    record, duplicate = await run_with_timeout(
        services, lambda: services.knowledge_base.store.add(name, data)
    )
    if duplicate:
        response.status_code = status.HTTP_200_OK
    return UploadResponse(document=record, duplicate=duplicate)


@router.post("/ingest", response_model=IngestResponse)
async def ingest(services: ServicesDep, request: IngestRequest | None = None) -> IngestResponse:
    """Chunk, embed and index documents that are not indexed yet."""
    ids = request.document_ids if request else None
    index = services.active_pipeline.index
    return await run_with_timeout(services, lambda: services.knowledge_base.ingest(index, ids))


@router.get("", response_model=DocumentListResponse)
def list_documents(services: ServicesDep) -> DocumentListResponse:
    documents = services.knowledge_base.documents(services.active_pipeline.index)
    return DocumentListResponse(documents=documents, total=len(documents))


@router.delete("/{document_id}", response_model=DeleteResponse)
def delete_document(document_id: str, services: ServicesDep) -> DeleteResponse:
    """Remove a document, its chunks and its vectors from every index."""
    removed = services.knowledge_base.delete(document_id)
    return DeleteResponse(document_id=document_id, chunks_removed=removed)
