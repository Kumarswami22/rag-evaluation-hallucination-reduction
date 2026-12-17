"""A persistent search index: FAISS vectors plus BM25 over the same chunks."""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

import bm25s
import faiss
import numpy as np

from app.core.text import tokenize
from app.ingestion.store import write_atomic
from app.schemas.documents import Chunk

logger = logging.getLogger(__name__)

Hit = tuple[Chunk, float]


class SearchIndex:
    """Chunks for one index configuration, searchable by vector or keyword.

    Vectors are L2-normalised in an exact inner-product index, so scores are cosine
    similarities. ``IndexIDMap2`` gives stable IDs, so adding or deleting one document never
    touches other documents' vectors. BM25 statistics (IDF, average length) are global, so that
    part is rebuilt lazily in memory from stored chunks; this needs no embedding calls.
    """

    def __init__(self, directory: Path) -> None:
        self._vector_path = directory / "index.faiss"
        self._chunk_path = directory / "chunks.json"
        self._lock = threading.RLock()
        self._chunks: dict[int, Chunk] = {}
        self._faiss: faiss.IndexIDMap2 | None = None
        self._bm25: bm25s.BM25 | None = None
        self._bm25_ids: list[int] = []
        self._load()

    def __len__(self) -> int:
        return len(self._chunks)

    @property
    def document_ids(self) -> set[str]:
        with self._lock:
            return {c.document_id for c in self._chunks.values()}

    @property
    def chunks(self) -> list[Chunk]:
        with self._lock:
            return list(self._chunks.values())

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if not chunks:
            return
        matrix = _normalize(vectors)
        if matrix.shape[0] != len(chunks):
            raise ValueError("Each chunk needs exactly one vector")
        with self._lock:
            if self._faiss is None:
                self._faiss = faiss.IndexIDMap2(faiss.IndexFlatIP(matrix.shape[1]))
            elif self._faiss.d != matrix.shape[1]:
                raise ValueError(f"Index has dimension {self._faiss.d}, got {matrix.shape[1]}")
            first = max(self._chunks, default=-1) + 1
            ids = np.arange(first, first + len(chunks), dtype=np.int64)
            self._faiss.add_with_ids(matrix, ids)
            self._chunks.update(zip(ids.tolist(), chunks, strict=True))
            self._bm25 = None
            self._save()

    def remove_documents(self, document_ids: set[str]) -> int:
        with self._lock:
            ids = [i for i, c in self._chunks.items() if c.document_id in document_ids]
            if not ids or self._faiss is None:
                return 0
            self._faiss.remove_ids(faiss.IDSelectorBatch(np.asarray(ids, dtype=np.int64)))
            for i in ids:
                del self._chunks[i]
            self._bm25 = None
            self._save()
            return len(ids)

    def search_vector(self, query_vector: np.ndarray, k: int) -> list[Hit]:
        with self._lock:
            if self._faiss is None or not self._chunks:
                return []
            query = _normalize(query_vector)
            if query.shape[1] != self._faiss.d:
                raise ValueError(f"Index has dimension {self._faiss.d}, got {query.shape[1]}")
            scores, ids = self._faiss.search(query, min(k, len(self._chunks)))
            return [
                (self._chunks[i], float(s))
                for i, s in zip(ids[0].tolist(), scores[0].tolist(), strict=True)
                if i >= 0
            ]

    def search_bm25(self, query: str, k: int) -> list[Hit]:
        """Top keyword matches. Chunks sharing no term with the query are never returned."""
        with self._lock:
            if self._bm25 is None:
                self._build_bm25()
            if self._bm25 is None:
                return []
            terms = [t for t in dict.fromkeys(tokenize(query)) if t in self._bm25.vocab_dict]
            if not terms:
                return []
            scores = self._bm25.get_scores(terms)
            order = np.argsort(-scores, kind="stable")[:k]
            return [
                (self._chunks[self._bm25_ids[i]], float(scores[i])) for i in order if scores[i] > 0
            ]

    def _build_bm25(self) -> None:
        self._bm25_ids = list(self._chunks)
        corpus = [tokenize(self._chunks[i].text) for i in self._bm25_ids]
        if any(corpus):
            self._bm25 = bm25s.BM25(method="lucene")  # Lucene's IDF is never negative
            self._bm25.index(corpus, show_progress=False)

    def _save(self) -> None:
        if self._faiss is None:
            return
        rows = [{"id": i, "chunk": c.model_dump(mode="json")} for i, c in self._chunks.items()]
        write_atomic(self._vector_path, faiss.serialize_index(self._faiss).tobytes())
        write_atomic(self._chunk_path, json.dumps(rows, ensure_ascii=False))

    def _load(self) -> None:
        if not (self._vector_path.exists() and self._chunk_path.exists()):
            return
        rows = json.loads(self._chunk_path.read_text(encoding="utf-8"))
        buffer = np.frombuffer(self._vector_path.read_bytes(), dtype=np.uint8)
        index: Any = faiss.deserialize_index(buffer)
        ids = {row["id"] for row in rows}
        if ids != set(faiss.vector_to_array(index.id_map).tolist()):
            # A crash between the two writes; documents are re-indexed on the next sync.
            logger.warning("index_inconsistent_discarded", extra={"path": str(self._vector_path)})
            return
        self._faiss = index
        self._chunks = {row["id"]: Chunk(**row["chunk"]) for row in rows}


def _normalize(vectors: np.ndarray) -> np.ndarray:
    matrix = np.atleast_2d(np.array(vectors, dtype=np.float32))
    faiss.normalize_L2(matrix)
    return matrix
