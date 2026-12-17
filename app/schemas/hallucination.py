"""Claim-level hallucination report.

Deterministic checks and the model's opinion are stored side by side, so a reader can always see
which kind of evidence a verdict rests on.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class ClaimVerdict(StrEnum):
    SUPPORTED = "supported"
    UNSUPPORTED = "unsupported"
    CONTRADICTED = "contradicted"


class HallucinationStatus(StrEnum):
    GROUNDED = "grounded"
    PARTIALLY_SUPPORTED = "partially_supported"
    HALLUCINATED = "hallucinated"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class EvidenceReference(BaseModel):
    marker: int
    chunk_id: str
    document_id: str
    document_name: str
    page_number: int | None = None
    text: str


class DeterministicCheck(BaseModel):
    """Reproducible comparison of a claim with its best matching passage."""

    token_coverage: float = Field(description="Share of the claim's content words in the passage")
    missing_values: list[str] = Field(
        description="Numbers, identifiers and names in the claim but not in the passage"
    )
    invented_values: list[str] = Field(
        description="Missing values that appear in none of the supplied sources"
    )
    negation_mismatch: bool
    score: float


class ModelCheck(BaseModel):
    """What the verifier model said. ``quote_verified`` is checked in code, not by the model."""

    verdict: ClaimVerdict
    quote: str | None
    quote_verified: bool
    reason: str


class ClaimAssessment(BaseModel):
    claim: str
    verdict: ClaimVerdict
    support_score: float = Field(ge=0, le=1)
    evidence: EvidenceReference | None
    deterministic: DeterministicCheck
    model: ModelCheck | None = None
    checks_agree: bool | None = Field(None, description="None if no model check was made")


class HallucinationReport(BaseModel):
    answer: str
    claims: list[ClaimAssessment]
    supporting_evidence: list[EvidenceReference]
    unsupported_claims: list[str]
    contradictions: list[str]
    faithfulness_score: float | None = Field(
        description="Supported claims divided by all claims; None if there are no claims"
    )
    status: HallucinationStatus
    source_references: list[str] = Field(description="Documents that support at least one claim")
    method: Literal["deterministic", "deterministic+model"]

    @property
    def flagged(self) -> bool:
        return self.status is not HallucinationStatus.GROUNDED
