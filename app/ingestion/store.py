"""Persistent document registry: original files, parsed text and metadata."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from datetime import UTC, datetime
from pathlib import Path

from app.core.exceptions import NotFoundError
from app.ingestion.parsers import parse_document
from app.schemas.documents import DocumentRecord, ParsedDocument


def write_atomic(path: Path, content: str | bytes) -> None:
    """Write through a temporary file so a crash never leaves a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    if isinstance(content, str):
        temporary.write_text(content, encoding="utf-8")
    else:
        temporary.write_bytes(content)
    os.replace(temporary, path)


class DocumentStore:
    """Stores documents by content hash.

    Hashing the *normalised text* means a re-upload is detected even if the file was renamed
    or re-saved with different whitespace.
    """

    def __init__(self, root: Path) -> None:
        self._files = root / "documents"
        self._parsed = root / "metadata" / "parsed"
        self._registry_path = root / "metadata" / "documents.json"
        self._lock = threading.RLock()
        self._records: dict[str, DocumentRecord] = {}
        if self._registry_path.exists():
            entries = json.loads(self._registry_path.read_text(encoding="utf-8"))
            self._records = {e["document_id"]: DocumentRecord(**e) for e in entries}

    def add(self, name: str, data: bytes) -> tuple[DocumentRecord, bool]:
        """Parse and register a document. Returns ``(record, is_duplicate)``."""
        name = Path(name.replace("\\", "/")).name  # drop any client-supplied directories
        parsed = parse_document(name, data)
        digest = hashlib.sha256("\f".join(p.text for p in parsed.pages).encode()).hexdigest()
        document_id = f"doc_{digest[:16]}"
        with self._lock:
            if existing := self._records.get(document_id):
                return existing, True
            suffix = Path(name).suffix.lower()
            has_pages = parsed.pages[0].number is not None
            record = DocumentRecord(
                document_id=document_id,
                name=name,
                file_type=suffix.lstrip("."),
                size_bytes=len(data),
                page_count=len(parsed.pages) if has_pages else None,
                content_sha256=digest,
                uploaded_at=datetime.now(UTC),
                metadata=parsed.metadata,
            )
            write_atomic(self._files / f"{document_id}{suffix}", data)
            write_atomic(self._parsed / f"{document_id}.json", parsed.model_dump_json())
            self._records[document_id] = record
            self._save()
            return record, False

    def list(self) -> list[DocumentRecord]:
        with self._lock:
            return sorted(self._records.values(), key=lambda r: (r.uploaded_at, r.document_id))

    def get(self, document_id: str) -> DocumentRecord:
        with self._lock:
            if document_id not in self._records:
                raise NotFoundError(f"No document with ID '{document_id}'")
            return self._records[document_id]

    def parsed(self, document_id: str) -> ParsedDocument:
        self.get(document_id)
        path = self._parsed / f"{document_id}.json"
        return ParsedDocument.model_validate_json(path.read_text(encoding="utf-8"))

    def delete(self, document_id: str) -> None:
        with self._lock:
            record = self.get(document_id)
            del self._records[document_id]
            self._save()
            (self._files / f"{document_id}.{record.file_type}").unlink(missing_ok=True)
            (self._parsed / f"{document_id}.json").unlink(missing_ok=True)

    def _save(self) -> None:
        rows = [r.model_dump(mode="json") for r in self._records.values()]
        write_atomic(self._registry_path, json.dumps(rows, indent=2))
