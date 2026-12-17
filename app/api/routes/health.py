from __future__ import annotations

from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel

from app import __version__
from app.api.dependencies import ServicesDep

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    answer_model: str
    judge_model: str
    embedding_model: str
    pipeline: str
    tracing: bool
    problems: list[str]


@router.get("/health", response_model=HealthResponse)
def health(services: ServicesDep) -> HealthResponse:
    """Report liveness and configuration problems. Makes no model calls."""
    settings = services.settings
    judge_provider, judge_model = settings.resolved_judge
    providers = {settings.llm_provider, judge_provider, settings.embedding_provider}
    problems = []
    if providers & {"gemini", "google"} and settings.google_api_key is None:
        problems.append("GOOGLE_API_KEY is not set")
    return HealthResponse(
        status="degraded" if problems else "ok",
        version=__version__,
        answer_model=f"{settings.llm_provider}/{settings.llm_model}",
        judge_model=f"{judge_provider}/{judge_model}",
        embedding_model=f"{settings.embedding_provider}/{settings.embedding_model}",
        pipeline=f"{settings.active_pipeline}: {services.active_pipeline.label}",
        tracing=services.tracer.enabled,
        problems=problems,
    )
