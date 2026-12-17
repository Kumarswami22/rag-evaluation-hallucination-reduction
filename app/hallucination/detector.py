"""Claim-level hallucination detection combining reproducible checks with a verifier model."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence

from pydantic import BaseModel

from app.core.exceptions import StructuredOutputError
from app.core.text import extract_numbers, split_sentences, token_coverage
from app.generation.llm import ChatModel
from app.generation.pipeline import is_abstention, strip_citations
from app.generation.prompts import CLAIMS_SYSTEM, VERIFY_SYSTEM, claims_prompt, verify_prompt
from app.hallucination import grounding
from app.schemas.documents import RetrievedChunk
from app.schemas.hallucination import (
    ClaimAssessment,
    ClaimVerdict,
    DeterministicCheck,
    HallucinationReport,
    HallucinationStatus,
    ModelCheck,
)
from app.tracking.tracer import Tracer

logger = logging.getLogger(__name__)

HALLUCINATED_BELOW = 0.5
EXTRACTED_FROM_ANSWER = 0.75  # share of a claim's words that must occur in the answer


class _Claims(BaseModel):
    claims: list[str]


class _Verdict(BaseModel):
    """Every field is required: models skip optional ones. The quote precedes the verdict so
    that the model looks for evidence before it decides."""

    claim_number: int
    quote: str
    source: int
    reason: str
    verdict: ClaimVerdict


class _Verdicts(BaseModel):
    verdicts: list[_Verdict]


class HallucinationDetector:
    """Verifies answers claim by claim.

    Without a model only the deterministic checks run. With one, neither side decides alone:
    a "supported" verdict needs a quote that really exists, a value found in no source fails the
    claim whatever the model says, and a near-verbatim match outweighs a model that misses it.
    """

    def __init__(self, llm: ChatModel | None, tracer: Tracer) -> None:
        self._llm = llm
        self._tracer = tracer

    def check(
        self, question: str, answer: str, contexts: Sequence[RetrievedChunk]
    ) -> HallucinationReport:
        with self._tracer.span("hallucination_check", inputs={"answer": answer}) as span:
            claims = [] if is_abstention(answer) else self._extract_claims(question, answer)
            report = self._report(answer, self._assess(question, claims, answer, contexts))
            span.end(report.model_dump(mode="json"))
        return report

    def _extract_claims(self, question: str, answer: str) -> list[str]:
        sentences = [
            re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", strip_citations(s))
            for s in split_sentences(answer)
        ]
        sentences = [s for s in sentences if s and not grounding.is_absence_statement(s)]
        if len(sentences) == 1 and is_fragment(sentences[0]):
            return [f"{question.strip()} {sentences[0]}"]
        compound = len(sentences) > 1 or any(
            re.search(r"[,;:](?!\d)| and | but ", s) for s in sentences
        )
        if self._llm is None or not compound:
            return sentences
        try:
            result = self._llm.complete_structured(
                claims_prompt(question, " ".join(sentences)), _Claims, CLAIMS_SYSTEM
            )
        except StructuredOutputError:
            logger.warning("claim_extraction_fell_back_to_sentences")
            return sentences
        # A claim that is not in the answer was invented by the extractor, not by the answer.
        claims = [
            c.strip()
            for c in dict.fromkeys(result.claims)
            if c.strip()
            and not grounding.is_absence_statement(c)
            and token_coverage(c, f"{question} {answer}") >= EXTRACTED_FROM_ANSWER
        ]
        # A value the extractor left out could be the hallucination, so check its sentence too.
        return claims + uncovered_sentences(sentences, claims)

    def _assess(
        self, question: str, claims: list[str], answer: str, contexts: Sequence[RetrievedChunk]
    ) -> list[ClaimAssessment]:
        if not claims:
            return []
        candidates = grounding.passages(contexts)
        verdicts = self._verify(claims, contexts)
        answer_values = frozenset(extract_numbers(strip_citations(answer)))
        assessments = []
        for number, claim in enumerate(claims, start=1):
            check, passage = grounding.check_claim(claim, candidates, answer_values, question)
            model, quoted = None, None
            if verdicts is not None:
                raw = verdicts.get(number)
                if raw is None:  # the model skipped this claim, which is not a confirmation
                    raw = _Verdict(
                        claim_number=number,
                        quote="",
                        source=0,
                        verdict=ClaimVerdict.UNSUPPORTED,
                        reason="The verifier gave no verdict",
                    )
                quoted = grounding.find_quote(raw.quote, raw.source, contexts)
                model = ModelCheck(
                    verdict=raw.verdict,
                    quote=raw.quote or None,
                    quote_verified=quoted is not None,
                    reason=raw.reason,
                )
            verdict = decide(check, model)
            evidence = quoted or (passage if verdict is not ClaimVerdict.UNSUPPORTED else None)
            assessments.append(
                ClaimAssessment(
                    claim=claim,
                    verdict=verdict,
                    support_score=_support_score(check, model, verdict),
                    evidence=grounding.reference(evidence) if evidence else None,
                    deterministic=check,
                    model=model,
                    checks_agree=None
                    if model is None
                    else grounding.is_supported(check) == (model.verdict is ClaimVerdict.SUPPORTED),
                )
            )
        return assessments

    def _verify(
        self, claims: list[str], contexts: Sequence[RetrievedChunk]
    ) -> dict[int, _Verdict] | None:
        if self._llm is None or not contexts:
            return None
        try:
            result = self._llm.complete_structured(
                verify_prompt(claims, contexts), _Verdicts, VERIFY_SYSTEM
            )
        except StructuredOutputError:
            logger.warning("claim_verification_fell_back_to_deterministic")
            return None
        return {v.claim_number: v for v in result.verdicts}

    def _report(self, answer: str, claims: list[ClaimAssessment]) -> HallucinationReport:
        supported = [c for c in claims if c.verdict is ClaimVerdict.SUPPORTED]
        contradicted = [c.claim for c in claims if c.verdict is ClaimVerdict.CONTRADICTED]
        score = len(supported) / len(claims) if claims else None
        if score is None:
            status = HallucinationStatus.INSUFFICIENT_EVIDENCE
        elif score == 1:
            status = HallucinationStatus.GROUNDED
        elif contradicted or score < HALLUCINATED_BELOW:
            status = HallucinationStatus.HALLUCINATED
        else:
            status = HallucinationStatus.PARTIALLY_SUPPORTED
        evidence = [c.evidence for c in supported if c.evidence]
        return HallucinationReport(
            answer=answer,
            claims=claims,
            supporting_evidence=evidence,
            unsupported_claims=[c.claim for c in claims if c.verdict is ClaimVerdict.UNSUPPORTED],
            contradictions=contradicted,
            faithfulness_score=score,
            status=status,
            source_references=list(dict.fromkeys(e.document_name for e in evidence)),
            method="deterministic+model" if any(c.model for c in claims) else "deterministic",
        )


def uncovered_sentences(sentences: list[str], claims: list[str]) -> list[str]:
    """Sentences with a number or code that no claim mentions; all if there are no claims."""
    if not claims:
        return sentences
    covered = set().union(*(grounding.claim_values(c) for c in claims))
    return [s for s in sentences if grounding.claim_values(s) - covered]


def is_fragment(answer: str) -> bool:
    """True for answers such as "Anselm Brandt" or "29 August 2023".

    Alone they claim nothing: a name is in the sources even if it belongs to another product.
    Together with the question they become a claim that can be checked.
    """
    return len(answer.split()) <= 4


def decide(check: DeterministicCheck, model: ModelCheck | None) -> ClaimVerdict:
    """Combine both checks into one verdict. See ``HallucinationDetector`` for the policy."""
    if model is None:
        if grounding.is_supported(check) and not check.negation_mismatch:
            return ClaimVerdict.SUPPORTED
        similar = check.token_coverage >= grounding.SUPPORT_COVERAGE
        return ClaimVerdict.CONTRADICTED if similar else ClaimVerdict.UNSUPPORTED

    if model.verdict is ClaimVerdict.CONTRADICTED and model.quote_verified:
        return ClaimVerdict.CONTRADICTED
    if check.invented_values:
        return ClaimVerdict.UNSUPPORTED
    if model.verdict is ClaimVerdict.SUPPORTED:
        confirmed = model.quote_verified or grounding.is_supported(check)
        return ClaimVerdict.SUPPORTED if confirmed else ClaimVerdict.UNSUPPORTED
    if grounding.is_supported(check, grounding.STRONG_COVERAGE) and not check.negation_mismatch:
        return ClaimVerdict.SUPPORTED
    return ClaimVerdict.UNSUPPORTED


def _support_score(
    check: DeterministicCheck, model: ModelCheck | None, verdict: ClaimVerdict
) -> float:
    if verdict is ClaimVerdict.CONTRADICTED:
        return 0.0
    if model is None:
        return check.score
    confidence = 0.0
    if model.verdict is ClaimVerdict.SUPPORTED:
        confidence = 1.0 if model.quote_verified else 0.5
    return round((check.score + confidence) / 2, 4)
