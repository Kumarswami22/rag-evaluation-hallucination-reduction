from __future__ import annotations

import io

import pytest
from docx import Document
from reportlab.pdfgen import canvas

from app.chunking.chunker import chunk_document
from app.core.config import IndexConfig, PipelineConfig
from app.core.exceptions import DocumentError, NotFoundError, UnsupportedDocumentError
from app.ingestion.knowledge_base import KnowledgeBase
from app.ingestion.parsers import normalize_text, parse_document
from app.schemas.documents import Page, ParsedDocument


def pdf_bytes(*pages: str) -> bytes:
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer)
    for text in pages:
        pdf.drawString(72, 720, text)
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def test_pdf_keeps_page_numbers():
    parsed = parse_document("a.pdf", pdf_bytes("First page text", "Second page text"))
    assert [(p.number, p.text) for p in parsed.pages] == [
        (1, "First page text"),
        (2, "Second page text"),
    ]


def test_docx_includes_tables_in_reading_order():
    document = Document()
    document.add_paragraph("Before")
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text, table.rows[0].cells[1].text = "Price", "49 euros"
    document.add_paragraph("After")
    buffer = io.BytesIO()
    document.save(buffer)
    text = parse_document("a.docx", buffer.getvalue()).pages[0].text
    assert text.index("Before") < text.index("Price | 49 euros") < text.index("After")


def test_markdown_title_becomes_metadata():
    assert parse_document("a.md", b"# My Title\n\nBody").metadata == {"title": "My Title"}


@pytest.mark.parametrize(
    ("name", "data", "error"),
    [
        ("a.exe", b"x", UnsupportedDocumentError),
        ("noextension", b"x", UnsupportedDocumentError),
        ("a.txt", b"   \n ", DocumentError),
        ("a.pdf", b"this is not a pdf", DocumentError),
        ("a.docx", b"this is not a docx", DocumentError),
        ("a.txt", b"\x00\xff\xfe\x00binary", DocumentError),
    ],
)
def test_bad_files_are_rejected(name, data, error):
    with pytest.raises(error):
        parse_document(name, data)


def test_normalize_text_joins_hyphenated_lines_and_keeps_paragraphs():
    assert normalize_text("a  mea-\nsurement\r\n\r\n\r\n\r\nnext\x07") == "a measurement\n\nnext"


def test_store_detects_duplicates_by_content(kb: KnowledgeBase):
    first, duplicate = kb.store.add("a.txt", b"Same  content here")
    again, duplicate_again = kb.store.add("renamed.txt", b"Same content here\n")
    assert (duplicate, duplicate_again) == (False, True)
    assert first.document_id == again.document_id
    assert len(kb.store.list()) == 1


def test_store_drops_client_supplied_directories(kb: KnowledgeBase):
    record, _ = kb.store.add("..\\..\\evil/../x.txt", b"content")
    assert record.name == "x.txt"


def test_registry_survives_restart(kb: KnowledgeBase, tmp_path, embedder):
    record, _ = kb.store.add("a.txt", b"Persistent content")
    reopened = KnowledgeBase(tmp_path / "kb", embedder)
    assert reopened.store.get(record.document_id) == record


def test_chunks_respect_size_keep_metadata_and_find_their_page():
    pages = [
        Page(text=" ".join(f"Page {n} sentence {i} here." for i in range(40)), number=n)
        for n in (1, 2, 3)
    ]
    config = IndexConfig(chunk_size=100, chunk_overlap=20)
    chunks = chunk_document("doc", "a.pdf", ParsedDocument(pages=pages), config, {"author": "A"})
    assert len({c.chunk_id for c in chunks}) == len(chunks) > 3
    assert {c.page_number for c in chunks} == {1, 2, 3}
    for chunk in chunks:
        assert chunk.text.startswith(f"Page {chunk.page_number} ")
        assert chunk.metadata["author"] == "A"
        assert (chunk.document_id, chunk.document_name) == ("doc", "a.pdf")


def test_smaller_chunks_give_more_chunks():
    parsed = ParsedDocument(
        pages=[Page(text=" ".join(f"Sentence number {i}." for i in range(300)))]
    )
    sizes = [
        len(chunk_document("d", "n", parsed, IndexConfig(chunk_size=s, chunk_overlap=0)))
        for s in (64, 256, 1024)
    ]
    assert sizes == sorted(sizes, reverse=True)
    assert len(set(sizes)) == 3


def test_overlap_must_be_smaller_than_chunk():
    with pytest.raises(ValueError, match="chunk_overlap"):
        IndexConfig(chunk_size=100, chunk_overlap=100)


def test_ingestion_is_incremental(loaded_kb: KnowledgeBase, config: PipelineConfig, embedder):
    before = list(embedder.embedded)
    record, _ = loaded_kb.store.add("new.txt", b"A completely new document.")
    result = loaded_kb.ingest(config.index)
    assert (result.documents_indexed, result.documents_skipped) == (1, 3)
    assert embedder.embedded == [*before, "A completely new document."]
    assert record.document_id in loaded_kb.index(config.index).document_ids


def test_ingest_unknown_document(loaded_kb: KnowledgeBase, config: PipelineConfig):
    with pytest.raises(NotFoundError):
        loaded_kb.ingest(config.index, ["doc_missing"])


def test_delete_removes_document_from_every_index(loaded_kb: KnowledgeBase, config):
    other = IndexConfig(chunk_size=64, chunk_overlap=0)
    loaded_kb.ingest(other)
    target = next(r for r in loaded_kb.store.list() if r.name == "leave.txt")
    assert loaded_kb.delete(target.document_id) >= 2
    for index_config in (config.index, other):
        index = loaded_kb.index(index_config)
        assert target.document_id not in index.document_ids
        assert all("parental" not in c.text for c, _ in index.search_bm25("parental leave", 5))
    with pytest.raises(NotFoundError):
        loaded_kb.delete(target.document_id)
