"""Evaluation dataset and result models.

Results keep three families of scores apart: ``deterministic`` (computed from labels, fully
reproducible), ``ragas`` and ``judge`` (opinions of a language model).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.generation.llm import Usage
from app.schemas.hallucination import HallucinationReport

Answerability = Literal["answerable", "partial", "unanswerable"]


class EvidenceLabel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document: str
    text: str


class EvalSample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    question: str
    ground_truth: str | None = None
    expected_documents: list[str] = Field(default_factory=list)
    evidence: list[EvidenceLabel] = Field(default_factory=list)
    answerability: Answerability = "answerable"
    category: str = "custom"
    split: Literal["dev", "test"] = "test"
    key_facts: list[list[str]] = Field(
        default_factory=list, description="Facts a correct answer contains; each lists spellings"
    )

    @model_validator(mode="after")
    def _unanswerable_has_no_evidence(self) -> EvalSample:
        if self.answerability == "unanswerable" and (self.evidence or self.key_facts):
            raise ValueError(f"{self.id}: an unanswerable sample cannot have evidence")
        return self


class EvalDataset(BaseModel):
    name: str
    version: str
    samples: list[EvalSample]

    @model_validator(mode="after")
    def _unique_ids(self) -> EvalDataset:
        if len({s.id for s in self.samples}) != len(self.samples):
            raise ValueError("Sample IDs must be unique")
        return self


class RetrievalMetrics(BaseModel):
    """Compared with labelled evidence. None for samples without evidence."""

    context_precision: float | None = Field(
        None, description="Average precision: are the relevant chunks ranked first?"
    )
    context_recall: float | None = Field(None, description="Share of evidence that was retrieved")
    hit_rate: float | None = Field(None, description="1 if any evidence was retrieved")
    mrr: float | None = Field(None, description="1 / rank of the first relevant chunk")
    document_recall: float | None = Field(None, description="Share of expected documents found")
    context_tokens: int = Field(0, description="Approximate size of the retrieved context")


class AnswerMetrics(BaseModel):
    key_fact_recall: float | None = Field(None, description="Share of labelled facts stated")
    abstention_correct: float = Field(description="1 if it answered or declined as it should")
    citation_validity: float | None = Field(
        None, description="Share of cited statements whose cited source supports them"
    )
    claim_support_rate: float | None = Field(
        None, description="Share of claims passing the deterministic grounding check"
    )


class DeterministicScores(BaseModel):
    retrieval: RetrievalMetrics
    answer: AnswerMetrics


class RagasScores(BaseModel):
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    answer_correctness: float | None = None
    context_precision: float | None = None
    context_recall: float | None = None
    context_relevancy: float | None = None
    errors: dict[str, str] = Field(default_factory=dict, description="Metrics that failed")


class JudgeCriterion(BaseModel):
    score: int = Field(ge=1, le=5)
    explanation: str


class JudgeAssessment(BaseModel):
    """Structured opinion of the judge model. Scores run from 1 (worst) to 5 (best)."""

    factual_correctness: JudgeCriterion
    evidence_support: JudgeCriterion
    relevance: JudgeCriterion
    completeness: JudgeCriterion
    citation_correctness: JudgeCriterion
    hallucination_severity: Literal["none", "minor", "major", "critical"]
    hallucination_explanation: str

    @property
    def mean_score(self) -> float:
        """Mean of the five criteria, rescaled to 0-1."""
        criteria = (
            self.factual_correctness,
            self.evidence_support,
            self.relevance,
            self.completeness,
            self.citation_correctness,
        )
        return sum((c.score - 1) / 4 for c in criteria) / len(criteria)


class Diagnosis(BaseModel):
    """Most likely reason for a poor answer, derived by rules from the other results."""

    cause: Literal[
        "ok",
        "retrieval_miss",
        "incomplete_retrieval",
        "poor_ranking",
        "false_abstention",
        "missed_abstention",
        "hallucination",
        "wrong_answer",
        "citation_error",
    ]
    explanation: str
    suggestion: str | None = None


class SampleResult(BaseModel):
    sample_id: str
    category: str
    answerability: Answerability
    question: str
    ground_truth: str | None
    answer: str
    abstained: bool
    retrieved_chunk_ids: list[str]
    deterministic: DeterministicScores
    hallucination: HallucinationReport
    ragas: RagasScores | None = None
    judge: JudgeAssessment | None = None
    judge_error: str | None = None
    diagnosis: Diagnosis
    retrieval_latency_ms: float
    generation_latency_ms: float
    generation_usage: Usage
    evaluation_usage: Usage = Field(description="Tokens spent on judging, not on answering")


class EvaluateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    samples: list[EvalSample] = Field(min_length=1, max_length=50)
    run_ragas: bool = True
    run_judge: bool = True


class EvaluateResponse(BaseModel):
    results: list[SampleResult]
    summary: dict[str, float | None]
    answer_model: str
    judge_model: str
