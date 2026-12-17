"""Metrics computed from labels, without any model."""

from __future__ import annotations

import re
from collections.abc import Sequence

from app.core.text import normalize_for_match, split_sentences, token_coverage
from app.generation.pipeline import cited_statements, strip_citations
from app.hallucination.grounding import check_claim, is_absence_statement, is_supported, passages
from app.schemas.documents import RetrievedChunk
from app.schemas.evaluation import AnswerMetrics, EvalSample, EvidenceLabel, RetrievalMetrics
from app.schemas.hallucination import HallucinationReport

PARTIAL_EVIDENCE_COVERAGE = 0.9


def contains_evidence(chunk: RetrievedChunk, evidence: EvidenceLabel) -> bool:
    """True if the chunk comes from the labelled document and holds the quoted evidence.

    Near-complete coverage of the words is enough, because PDF extraction and chunk borders can
    break a literal match.
    """
    if chunk.chunk.document_name != evidence.document:
        return False
    if normalize_for_match(evidence.text) in normalize_for_match(chunk.chunk.text):
        return True
    return any(
        token_coverage(evidence.text, sentence) >= PARTIAL_EVIDENCE_COVERAGE
        for sentence in split_sentences(chunk.chunk.text)
    )


def retrieval_metrics(sample: EvalSample, chunks: Sequence[RetrievedChunk]) -> RetrievalMetrics:
    tokens = sum(len(c.chunk.text) for c in chunks) // 4
    expected = set(sample.expected_documents) or {e.document for e in sample.evidence}
    retrieved_documents = {c.chunk.document_name for c in chunks}
    document_recall = len(expected & retrieved_documents) / len(expected) if expected else None
    if not sample.evidence:
        return RetrievalMetrics(document_recall=document_recall, context_tokens=tokens)
    found = [[contains_evidence(c, e) for e in sample.evidence] for c in chunks]
    relevant = [any(row) for row in found]
    recalled = [any(row[i] for row in found) for i in range(len(sample.evidence))]
    precisions = [sum(relevant[: i + 1]) / (i + 1) for i, r in enumerate(relevant) if r]
    return RetrievalMetrics(
        context_precision=sum(precisions) / len(precisions) if precisions else 0.0,
        context_recall=sum(recalled) / len(recalled),
        hit_rate=float(any(relevant)),
        mrr=1 / (relevant.index(True) + 1) if any(relevant) else 0.0,
        document_recall=document_recall,
        context_tokens=tokens,
    )


def key_fact_recall(answer: str, key_facts: list[list[str]]) -> float | None:
    if not key_facts:
        return None
    text = normalize_for_match(strip_citations(answer))
    return sum(any(_mentions(text, s) for s in fact) for fact in key_facts) / len(key_facts)


def citation_validity(
    answer: str, chunks: Sequence[RetrievedChunk], question: str = ""
) -> float | None:
    """Check every cited statement against the sources it cites. None if nothing is cited."""
    checks = []
    for statement, markers in cited_statements(answer):
        if is_absence_statement(statement):
            continue
        sources = [chunks[m - 1] for m in markers if 1 <= m <= len(chunks)]
        check, _ = check_claim(statement, passages(sources), question=question)
        checks.append(is_supported(check))
    return sum(checks) / len(checks) if checks else None


def answer_metrics(
    sample: EvalSample,
    answer: str,
    abstained: bool,
    chunks: Sequence[RetrievedChunk],
    report: HallucinationReport,
) -> AnswerMetrics:
    should_abstain = sample.answerability == "unanswerable"
    claims = report.claims
    return AnswerMetrics(
        key_fact_recall=key_fact_recall(answer, sample.key_facts),
        abstention_correct=float(abstained == should_abstain),
        citation_validity=citation_validity(answer, chunks, sample.question),
        claim_support_rate=sum(is_supported(c.deterministic) for c in claims) / len(claims)
        if claims
        else None,
    )


def _mentions(normalized_text: str, phrase: str) -> bool:
    """Whole-value match, so that "48" is not found inside "148" or "48.5"."""
    pattern = re.escape(normalize_for_match(phrase))
    return bool(re.search(rf"(?<![\w.,-]){pattern}(?![\w-]|[.,]\d)", normalized_text))
