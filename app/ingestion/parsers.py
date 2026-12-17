"""Text and metadata extraction for PDF, DOCX, Markdown and plain text."""

from __future__ import annotations

import io
import re
import unicodedata
from collections.abc import Callable
from pathlib import Path
from typing import Any

from docx import Document as open_docx
from docx.table import Table
from docx.text.paragraph import Paragraph
from pypdf import PdfReader

from app.core.exceptions import DocumentError, UnsupportedDocumentError
from app.schemas.documents import Page, ParsedDocument


def normalize_text(text: str) -> str:
    """Normalise unicode, control characters, line-break hyphenation and whitespace.

    Paragraph breaks survive because the chunker uses them as preferred split points.
    """
    text = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(c for c in text if c in "\n\t" or unicodedata.category(c)[0] != "C")
    text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _parse_pdf(data: bytes) -> ParsedDocument:
    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted and not reader.decrypt(""):
        raise DocumentError("The PDF is password protected")
    pages = [Page(text=p.extract_text() or "", number=i) for i, p in enumerate(reader.pages, 1)]
    info = reader.metadata
    metadata = {"title": info.title, "author": info.author} if info else {}
    return ParsedDocument(pages=pages, metadata=metadata)


def _parse_docx(data: bytes) -> ParsedDocument:
    document = open_docx(io.BytesIO(data))
    blocks: list[str] = []
    for block in document.iter_inner_content():  # paragraphs and tables in reading order
        if isinstance(block, Paragraph):
            blocks.append(block.text)
        elif isinstance(block, Table):
            rows = (" | ".join(cell.text.strip() for cell in row.cells) for row in block.rows)
            blocks.append("\n".join(rows))
    props = document.core_properties
    return ParsedDocument(
        pages=[Page(text="\n\n".join(b for b in blocks if b.strip()))],
        metadata={"title": props.title, "author": props.author},
    )


def _decode(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        if b"\x00" in data:
            raise DocumentError("The file looks binary, not text") from None
        return data.decode("cp1252", errors="replace")


def _parse_text(data: bytes) -> ParsedDocument:
    return ParsedDocument(pages=[Page(text=_decode(data))])


def _parse_markdown(data: bytes) -> ParsedDocument:
    text = _decode(data)
    heading = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
    return ParsedDocument(
        pages=[Page(text=text)], metadata={"title": heading.group(1).strip() if heading else None}
    )


PARSERS: dict[str, Callable[[bytes], ParsedDocument]] = {
    ".pdf": _parse_pdf,
    ".docx": _parse_docx,
    ".md": _parse_markdown,
    ".markdown": _parse_markdown,
    ".txt": _parse_text,
}


def parse_document(name: str, data: bytes) -> ParsedDocument:
    """Parse and normalise a document, raising ``DocumentError`` if it has no usable text."""
    parser = PARSERS.get(Path(name).suffix.lower())
    if parser is None:
        supported = ", ".join(sorted(PARSERS))
        raise UnsupportedDocumentError(f"Unsupported file type for '{name}'. Use: {supported}")
    try:
        parsed = parser(data)
    except DocumentError:
        raise
    except Exception as exc:  # parser libraries raise many unrelated types on corrupt input
        raise DocumentError(f"Could not parse '{name}': {exc}") from exc

    pages = [Page(text=normalize_text(p.text), number=p.number) for p in parsed.pages]
    pages = [p for p in pages if p.text]
    if not pages:
        raise DocumentError(f"'{name}' contains no extractable text (is it a scanned image?)")
    metadata: dict[str, Any] = {k: v for k, v in parsed.metadata.items() if v}
    return ParsedDocument(pages=pages, metadata=metadata)
