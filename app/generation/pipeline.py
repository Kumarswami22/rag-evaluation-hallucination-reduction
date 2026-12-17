"""Retrieval-augmented answer generation with traceable citations."""

from __future__ import annotations

import re
import time

from app.core.config import PipelineConfig
from app.core.exceptions import EmptyIndexError
from app.core.text import normalize_for_match, split_sentences
from app.generation.llm import ChatModel, Usage, track_usage
from app.generation.prompts import ABSTENTION, ANSWER_SYSTEM, PROMPT_VERSION, answer_prompt
from app.ingestion.knowledge_base import KnowledgeBase
from app.retrieval.retriever import Retriever
from app.schemas.documents import RetrievedChunk
from app.schemas.rag import Citation, RagAnswer
from app.tracking.tracer import Tracer

_CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_LEADING_CITATIONS = re.compile(rf"(?:{_CITATION.pattern}\s*)+")
_ABSTENTION_KEY = normalize_for_match(ABSTENTION).rstrip(".")


def cited_markers(text: str) -> list[int]:
    """Citation numbers in order of first use: ``[2][1, 3]`` gives ``[2, 1, 3]``."""
    numbers = (int(n) for group in _CITATION.findall(text) for n in group.split(","))
    return list(dict.fromkeys(numbers))


def strip_citations(text: str) -> str:
    return re.sub(r"\s+([.,;:])", r"\1", _CITATION.sub("", text)).strip()


def cited_sentences(answer: str) -> list[str]:
    """Sentences with their citations, also when a citation follows the full stop.

    In "A. [1] B." the citation belongs to A, unless A already has one.
    """
    sentences: list[str] = []
    for part in split_sentences(answer):
        leading = _LEADING_CITATIONS.match(part)
        if leading and sentences and not cited_markers(sentences[-1]):
            sentences[-1] += f" {leading.group().strip()}"
            part = part[leading.end() :]
        if strip_citations(part):
            sentences.append(part)
    return sentences


def cited_statements(answer: str) -> list[tuple[str, list[int]]]:
    """Each piece of text with the sources cited for it.

    "A is 1 [1], while B is 2 [2]." yields two statements, because each citation vouches only for
    the words before it.
    """
    statements: list[tuple[str, list[int]]] = []
    for sentence in cited_sentences(answer):
        start = 0
        for group in re.finditer(rf"(?:{_CITATION.pattern}\s*)+", sentence):
            text = sentence[start : group.start()].strip(" ,;.")
            if text:
                statements.append((text, cited_markers(group.group())))
            start = group.end()
    return statements


def is_abstention(answer: str) -> bool:
    """True if the answer is the agreed refusal sentence, with or without extra explanation."""
    return normalize_for_match(strip_citations(answer)).startswith(_ABSTENTION_KEY)


def resolve_citations(
    answer: str, contexts: list[RetrievedChunk]
) -> tuple[list[Citation], list[int]]:
    """Map citation numbers to sources. Returns ``(citations, numbers without a source)``."""
    citations, invalid = [], []
    for marker in cited_markers(answer):
        if not 1 <= marker <= len(contexts):
            invalid.append(marker)
            continue
        chunk = contexts[marker - 1].chunk
        citations.append(
            Citation(
                marker=marker,
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                document_name=chunk.document_name,
                page_number=chunk.page_number,
                text=chunk.text,
            )
        )
    return citations, invalid


class RagPipeline:
    def __init__(
        self, knowledge_base: KnowledgeBase, retriever: Retriever, llm: ChatModel, tracer: Tracer
    ) -> None:
        self._kb = knowledge_base
        self._retriever = retriever
        self._llm = llm
        self._tracer = tracer

    def answer(self, question: str, config: PipelineConfig) -> RagAnswer:
        index = self._kb.index(config.index)
        if not len(index):
            raise EmptyIndexError("No documents are indexed. Upload and ingest documents first.")
        metadata = {"prompt_version": PROMPT_VERSION, "pipeline": config.label}
        with self._tracer.span("rag_query", inputs={"question": question}, metadata=metadata) as s:
            contexts, retrieval_ms = self._retriever.retrieve(index, question, config)
            usage = Usage()
            started = time.perf_counter()
            if contexts:
                with track_usage() as usage:
                    text = self._llm.complete(answer_prompt(question, contexts), ANSWER_SYSTEM)
            else:
                text = ABSTENTION  # nothing matched, so there is nothing to base an answer on
            generation_ms = (time.perf_counter() - started) * 1000

            abstained = is_abstention(text)
            citations, invalid = ([], []) if abstained else resolve_citations(text, contexts)
            s.end({"answer": text, "abstained": abstained})
        return RagAnswer(
            question=question,
            answer=text,
            abstained=abstained,
            citations=citations,
            invalid_citations=invalid,
            contexts=contexts,
            retrieval_latency_ms=retrieval_ms,
            generation_latency_ms=generation_ms,
            usage=usage,
        )
