"""Sentence-aware chunking with page attribution."""

from __future__ import annotations

from bisect import bisect_right
from typing import Any

from llama_index.core.node_parser import SentenceSplitter

from app.core.config import IndexConfig
from app.schemas.documents import Chunk, ParsedDocument


def chunk_document(
    document_id: str,
    document_name: str,
    parsed: ParsedDocument,
    config: IndexConfig,
    metadata: dict[str, Any] | None = None,
) -> list[Chunk]:
    """Split a document into chunks of at most ``config.chunk_size`` tokens.

    The document is split as one text rather than page by page. Otherwise page length would cap
    the effective chunk size and make chunk-size experiments on PDFs meaningless. Each chunk is
    attributed to the page on which it starts.
    """
    full_text = "\n\n".join(page.text for page in parsed.pages)
    page_starts: list[int] = []
    offset = 0
    for page in parsed.pages:
        page_starts.append(offset)
        offset += len(page.text) + 2

    splitter = SentenceSplitter(chunk_size=config.chunk_size, chunk_overlap=config.chunk_overlap)
    chunks: list[Chunk] = []
    search_from = 0
    for text in splitter.split_text(full_text):
        # Chunks start in document order, so searching forwards from the previous start finds
        # the right occurrence even when boilerplate repeats.
        start = full_text.find(text, search_from)
        if start < 0:
            start = search_from
        page = parsed.pages[bisect_right(page_starts, start) - 1]
        chunks.append(
            Chunk(
                chunk_id=f"{document_id}_c{len(chunks):04d}",
                document_id=document_id,
                document_name=document_name,
                ordinal=len(chunks),
                text=text,
                page_number=page.number,
                metadata={**(metadata or {}), "start_char": start},
            )
        )
        search_from = start + 1
    return chunks
