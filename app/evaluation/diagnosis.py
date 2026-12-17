"""Rules that explain why an answer is poor and what to change."""

from __future__ import annotations

from app.schemas.evaluation import DeterministicScores, Diagnosis, EvalSample
from app.schemas.hallucination import HallucinationReport, HallucinationStatus


def diagnose(
    sample: EvalSample,
    abstained: bool,
    scores: DeterministicScores,
    report: HallucinationReport,
    candidate_recall: float | None,
) -> Diagnosis:
    """Find the earliest stage that failed: later stages cannot repair missing evidence.

    ``candidate_recall`` is the recall before the top-k cut. It separates evidence that was never
    found from evidence that was found but ranked too low.
    """
    if sample.answerability == "unanswerable":
        if abstained:
            return Diagnosis(cause="ok", explanation="Correctly declined to answer.")
        return Diagnosis(
            cause="missed_abstention",
            explanation="The documents hold no answer, but the model gave one.",
            suggestion="Strengthen the refusal rule, or reject answers with unsupported claims.",
        )

    facts = scores.answer.key_fact_recall
    recall = scores.retrieval.context_recall
    correct = facts == 1 if facts is not None else not abstained
    hallucinated = report.status in (
        HallucinationStatus.HALLUCINATED,
        HallucinationStatus.PARTIALLY_SUPPORTED,
    )
    if correct and not abstained and not hallucinated:
        if scores.answer.citation_validity is not None and scores.answer.citation_validity < 1:
            return Diagnosis(
                cause="citation_error",
                explanation="The answer is right, but a cited source does not support it.",
                suggestion="Use fewer or smaller chunks so sources are easier to tell apart.",
            )
        return Diagnosis(cause="ok", explanation="Correct and supported by the sources.")

    if recall is not None and recall < 1:
        if candidate_recall is not None and candidate_recall > recall:
            return Diagnosis(
                cause="poor_ranking",
                explanation="Evidence was among the candidates but ranked below the top-k cut.",
                suggestion="Enable reranking, raise top_k or adjust the fusion weights.",
            )
        if recall == 0:
            return Diagnosis(
                cause="retrieval_miss",
                explanation="None of the evidence was retrieved.",
                suggestion="Use hybrid retrieval, raise candidate_k or change the chunk size.",
            )
        return Diagnosis(
            cause="incomplete_retrieval",
            explanation="Only part of the evidence was retrieved.",
            suggestion="Raise top_k, or split questions that need several documents.",
        )
    if abstained:
        return Diagnosis(
            cause="false_abstention",
            explanation="The evidence was retrieved, but the model declined to answer.",
            suggestion="Reduce distracting context, relax the refusal rule or change model.",
        )
    if hallucinated:
        return Diagnosis(
            cause="hallucination",
            explanation="The evidence was retrieved, but the answer adds unsupported claims.",
            suggestion="Tighten the prompt, lower the temperature or use a stronger model.",
        )
    return Diagnosis(
        cause="wrong_answer",
        explanation="The evidence was retrieved, but a required fact is missing or wrong.",
        suggestion="Reduce distracting context or use a stronger model.",
    )
