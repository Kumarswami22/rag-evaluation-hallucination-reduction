"""Experiment configuration, results and API models."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.core.config import PipelineConfig, RetrievalMode
from app.schemas.evaluation import SampleResult

Metrics = dict[str, float | None]


class Strategy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: RetrievalMode
    rerank: bool = False
    bm25_weight: float = Field(0.5, ge=0)
    vector_weight: float = Field(0.5, ge=0)
    rrf_k: int = Field(60, ge=1)
    candidate_k: int = Field(20, ge=1)


class Grid(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_sizes: list[int] = Field(min_length=1)
    overlap_ratios: list[float] = Field(min_length=1)
    top_k: list[int] = Field(min_length=1)
    strategies: list[Strategy] = Field(min_length=1)

    def configurations(self) -> list[PipelineConfig]:
        return [
            PipelineConfig(
                chunk_size=size,
                chunk_overlap=round(size * ratio),
                top_k=k,
                **strategy.model_dump(),
            )
            for size in self.chunk_sizes
            for ratio in self.overlap_ratios
            for strategy in self.strategies
            for k in self.top_k
        ]


class Objective(BaseModel):
    model_config = ConfigDict(extra="forbid")

    weights: dict[str, float] = Field(min_length=1)
    max_drop: dict[str, float] = Field(default_factory=dict)


class AnswerStage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    finalists: int = Field(2, ge=1, le=10)
    samples_per_category: int | None = Field(None, ge=1)
    judge: bool = True
    ragas_metrics: list[str] = Field(default_factory=list)
    relevancy_questions: int = Field(3, ge=1)


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    baseline: str
    grid: Grid
    retrieval_objective: Objective
    answer_stage: AnswerStage
    answer_objective: Objective


class SweepRow(BaseModel):
    """Retrieval quality of one configuration."""

    label: str
    config: PipelineConfig
    dev: Metrics
    test: Metrics
    objective: float | None = Field(description="Computed on the dev split")


class AnswerRun(BaseModel):
    """One configuration evaluated end to end on one split."""

    label: str
    config: PipelineConfig
    split: Literal["dev", "test"]
    metrics: Metrics
    objective: float | None
    violations: list[str] = Field(
        default_factory=list, description="Guardrails broken relative to the baseline"
    )
    diagnoses: dict[str, int]
    results: list[SampleResult]


class MetricComparison(BaseModel):
    metric: str
    baseline: float
    optimized: float
    change: float
    change_percent: float | None = Field(description="None if the baseline is zero")
    ci_low: float = Field(description="95% paired bootstrap interval of the change")
    ci_high: float
    samples: int
    higher_is_better: bool
    conclusive: bool = Field(description="True if the interval excludes zero")


class Environment(BaseModel):
    """What is needed to repeat or question a result."""

    answer_model: str | None
    judge_model: str | None
    embedding_model: str
    reranker_model: str
    temperature: float
    prompt_version: str
    dataset: str
    dataset_fingerprint: str
    corpus_fingerprint: str
    documents: int
    packages: dict[str, str]


class Experiment(BaseModel):
    experiment_id: str
    status: Literal["running", "completed", "failed", "interrupted"]
    source: Literal["cli", "api"]
    created_at: datetime
    finished_at: datetime | None = None
    progress: str = ""
    error: str | None = None
    settings: ExperimentConfig
    environment: Environment | None = None
    baseline: PipelineConfig
    sweep: list[SweepRow] = Field(default_factory=list)
    sweep_source: str | None = Field(None, description="Experiment the sweep was reused from")
    answer_runs: list[AnswerRun] = Field(default_factory=list)
    winner: PipelineConfig | None = Field(None, description="Best configuration on dev")
    recommended: PipelineConfig | None = Field(
        None, description="The winner if it also holds up on test, otherwise the baseline"
    )
    recommendation: str = ""
    comparison: list[MetricComparison] = Field(default_factory=list)


class ExperimentRunRequest(BaseModel):
    """Optional changes to config/experiments.yaml for this run."""

    model_config = ConfigDict(extra="forbid")

    grid: Grid | None = None
    answer_stage: AnswerStage | None = None


class ExperimentSummary(BaseModel):
    experiment_id: str
    status: str
    created_at: datetime
    finished_at: datetime | None
    progress: str
    configurations: int
    recommended: str | None
    recommendation: str


class ExperimentListResponse(BaseModel):
    experiments: list[ExperimentSummary]
    total: int


def summarize(experiment: Experiment) -> ExperimentSummary:
    values: dict[str, Any] = experiment.model_dump(
        include={"experiment_id", "status", "created_at", "finished_at", "progress"}
    )
    return ExperimentSummary(
        **values,
        configurations=len(experiment.sweep),
        recommended=experiment.recommended.label if experiment.recommended else None,
        recommendation=experiment.recommendation,
    )
