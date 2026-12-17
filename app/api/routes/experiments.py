from __future__ import annotations

from fastapi import APIRouter, status

from app.api.dependencies import ExperimentsDep
from app.schemas.experiments import (
    Experiment,
    ExperimentListResponse,
    ExperimentRunRequest,
    ExperimentSummary,
    summarize,
)

router = APIRouter(prefix="/rag/experiments", tags=["experiments"])


@router.post("/run", response_model=ExperimentSummary, status_code=status.HTTP_202_ACCEPTED)
def run_experiment(
    manager: ExperimentsDep, request: ExperimentRunRequest | None = None
) -> ExperimentSummary:
    """Start an experiment in the background. Poll its ID for progress and results."""
    return summarize(manager.start(request or ExperimentRunRequest()))


@router.get("", response_model=ExperimentListResponse)
def list_experiments(manager: ExperimentsDep) -> ExperimentListResponse:
    summaries = [summarize(e) for e in manager.store.list()]
    return ExperimentListResponse(experiments=summaries, total=len(summaries))


@router.get("/{experiment_id}", response_model=Experiment)
def get_experiment(experiment_id: str, manager: ExperimentsDep) -> Experiment:
    return manager.store.load(experiment_id)
