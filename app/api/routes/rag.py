from __future__ import annotations

from fastapi import APIRouter

from app.api.dependencies import ServicesDep, run_with_timeout
from app.evaluation.engine import mean_metrics, sample_metrics
from app.evaluation.ragas_evaluator import ALL_METRICS
from app.schemas.evaluation import EvaluateRequest, EvaluateResponse
from app.schemas.rag import QueryRequest, QueryResponse

router = APIRouter(prefix="/rag", tags=["rag"])


@router.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest, services: ServicesDep) -> QueryResponse:
    """Answer from the indexed documents, with citations and a claim-by-claim check."""

    def work() -> QueryResponse:
        config = request.overrides.apply(services.active_pipeline)
        answer = services.rag().answer(request.question, config)
        report = None
        if request.check_hallucination:
            report = services.detector.check(request.question, answer.answer, answer.contexts)
        flagged = report.flagged if report else answer.abstained
        return QueryResponse(
            **answer.model_dump(),
            flagged=flagged or bool(answer.invalid_citations),
            hallucination=report,
        )

    return await run_with_timeout(services, work)


@router.post("/evaluate", response_model=EvaluateResponse)
async def evaluate(request: EvaluateRequest, services: ServicesDep) -> EvaluateResponse:
    """Evaluate the active pipeline on your own questions against the uploaded documents.

    Each question makes many model calls. Use an experiment for more than a few questions.
    """

    def work() -> EvaluateResponse:
        engine = services.evaluation_engine(
            services.knowledge_base,
            ragas_metrics=ALL_METRICS if request.run_ragas else (),
            run_judge=request.run_judge,
        )
        config = services.active_pipeline
        results = [engine.evaluate(sample, config) for sample in request.samples]
        return EvaluateResponse(
            results=results,
            summary=mean_metrics([sample_metrics(r) for r in results]),
            answer_model=services.llm.name,
            judge_model=services.judge_llm.name,
        )

    return await run_with_timeout(services, work)
