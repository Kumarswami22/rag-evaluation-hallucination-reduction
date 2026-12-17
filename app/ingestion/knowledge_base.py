"""Documents plus the search indexes built from them."""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path

from app.chunking.chunker import chunk_document
from app.core.config import IndexConfig, stable_hash
from app.embeddings.factory import Embedder
from app.ingestion.store import DocumentStore, write_atomic
from app.retrieval.index import SearchIndex
from app.schemas.documents import DocumentRecord, IngestResponse

logger = logging.getLogger(__name__)


class KnowledgeBase:
    """One document collection with an index per (embedding model, chunking) combination.

    Several indexes can coexist, so experiments with other chunk sizes do not disturb the index
    that serves queries, and a finished index is reused instead of rebuilt.
    """

    def __init__(self, root: Path, embedder: Embedder) -> None:
        self.store = DocumentStore(root)
        self._embedder = embedder
        self._index_root = root / "faiss"
        self._indexes: dict[Path, SearchIndex] = {}
        self._lock = threading.RLock()

    def index(self, config: IndexConfig) -> SearchIndex:
        description = {
            "embedding_model": self._embedder.name,
            "chunk_size": config.chunk_size,
            "chunk_overlap": config.chunk_overlap,
        }
        directory = self._index_root / stable_hash(description)
        with self._lock:
            if directory not in self._indexes:
                write_atomic(directory / "manifest.json", json.dumps(description, indent=2))
            return self._open(directory)

    def ingest(self, config: IndexConfig, document_ids: list[str] | None = None) -> IngestResponse:
        """Index documents that are not indexed yet. Existing vectors are left untouched."""
        started = time.perf_counter()
        requested = (
            [self.store.get(i) for i in dict.fromkeys(document_ids)]
            if document_ids is not None
            else self.store.list()
        )
        index = self.index(config)
        with self._lock:  # one writer at a time, otherwise two requests could add a document twice
            present = index.document_ids
            pending = [r for r in requested if r.document_id not in present]
            added = 0
            for record in pending:
                chunks = chunk_document(
                    record.document_id,
                    record.name,
                    self.store.parsed(record.document_id),
                    config,
                    {"file_type": record.file_type, **record.metadata},
                )
                vectors = self._embedder.embed_documents([c.text for c in chunks])
                index.add(chunks, vectors)
                added += len(chunks)
        result = IngestResponse(
            documents_indexed=len(pending),
            documents_skipped=len(requested) - len(pending),
            chunks_added=added,
            total_chunks=len(index),
            duration_ms=(time.perf_counter() - started) * 1000,
        )
        logger.info("ingest_completed", extra=result.model_dump())
        return result

    def documents(self, config: IndexConfig) -> list[DocumentRecord]:
        """All documents, with ``status`` relative to the given index."""
        present = self.index(config).document_ids
        return [
            r.model_copy(update={"status": "ingested" if r.document_id in present else "uploaded"})
            for r in self.store.list()
        ]

    def delete(self, document_id: str) -> int:
        """Delete a document everywhere. Returns the number of chunks removed."""
        self.store.get(document_id)
        with self._lock:
            removed = sum(
                self._open(path.parent).remove_documents({document_id})
                for path in self._index_root.glob("*/manifest.json")
            )
            self.store.delete(document_id)
        return removed

    def _open(self, directory: Path) -> SearchIndex:
        if directory not in self._indexes:
            self._indexes[directory] = SearchIndex(directory)
        return self._indexes[directory]
