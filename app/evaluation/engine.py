"""Runs a pipeline on evaluation samples and scores every result."""

from __future__ import annotations

import statistics
from collections.abc import Sequence

from app.core.config import PipelineConfig
from app.core.exceptions import ProviderError
from app.evaluation.deterministic import answer_metrics, retrieval_metrics
from app.evaluation.diagnosis import diagnose
from app.evaluation.judge import LLMJudge
from app.evaluation.ragas_evaluator import RagasEvaluator
from app.generation.llm import track_usage
from app.generation.pipeline import RagPipeline
from app.hallucination.detector import HallucinationDetector
from app.ingestion.knowledge_base import KnowledgeBase
from app.retrieval.retriever import Retriever
from app.schemas.evaluation import DeterministicScores, EvalSample, SampleResult
from app.schemas.hallucination import ClaimVerdict
from app.tracking.tracer import Tracer


class EvaluationEngine:
    def __init__(
        self,
        knowledge_base: KnowledgeBase,
        retriever: Retriever,
        pipeline: RagPipeline,
        detector: HallucinationDetector,
        tracer: Tracer,
        ragas: RagasEvaluator | None = None,
        judge: LLMJudge | None = None,
    ) -> None:
        self._kb = knowledge_base
        self._retriever = retriever
        self._pipeline = pipeline
        self._detector = detector
        self._tracer = tracer
        self._ragas = ragas
        self._judge = judge

    def evaluate(self, sample: EvalSample, config: PipelineConfig) -> SampleResult:
        inputs = {"sample_id": sample.id, "question": sample.question}
        with self._tracer.span("evaluate_sample", inputs=inputs) as span:
            answer = self._pipeline.answer(sample.question, config)
            contexts = answer.contexts
            judge = judge_error = ragas = None
            with track_usage() as evaluation_usage:
                report = self._detector.check(sample.question, answer.answer, contexts)
                if self._ragas:
                    texts = [c.chunk.text for c in contexts]
                    ragas = self._ragas.evaluate(sample, answer.answer, answer.abstained, texts)
                if self._judge:
                    try:
                        judge = self._judge.assess(sample, answer.answer, contexts)
                    except ProviderError as exc:
                        judge_error = str(exc)

            scores = DeterministicScores(
                retrieval=retrieval_metrics(sample, contexts),
                answer=answer_metrics(sample, answer.answer, answer.abstained, contexts, report),
            )
            result = SampleResult(
                sample_id=sample.id,
                category=sample.category,
                answerability=sample.answerability,
                question=sample.question,
                ground_truth=sample.ground_truth,
                answer=answer.answer,
                abstained=answer.abstained,
                retrieved_chunk_ids=[c.chunk.chunk_id for c in contexts],
                deterministic=scores,
                hallucination=report,
                ragas=ragas,
                judge=judge,
                judge_error=judge_error,
                diagnosis=diagnose(
                    sample,
                    answer.abstained,
                    scores,
                    report,
                    self._candidate_recall(sample, config, scores),
                ),
                retrieval_latency_ms=answer.retrieval_latency_ms,
                generation_latency_ms=answer.generation_latency_ms,
                generation_usage=answer.usage,
                evaluation_usage=evaluation_usage,
            )
            metrics = sample_metrics(result)
            span.end({"answer": answer.answer, "diagnosis": result.diagnosis.cause, **metrics})
        self._tracer.score(span.run_id, metrics)
        return result

    def _candidate_recall(
        self, sample: EvalSample, config: PipelineConfig, scores: DeterministicScores
    ) -> float | None:
        recall = scores.retrieval.context_recall
        if recall is None or recall == 1:
            return recall
        ranked = self._retriever.rank(self._kb.index(config.index), sample.question, config)
        return retrieval_metrics(sample, ranked).context_recall


def sample_metrics(result: SampleResult) -> dict[str, float | None]:
    """Flatten a result. The prefix of each name tells how the number was produced."""
    report = result.hallucination
    metrics: dict[str, float | None] = {
        f"retrieval.{k}": v for k, v in result.deterministic.retrieval.model_dump().items()
    }
    metrics |= {f"answer.{k}": v for k, v in result.deterministic.answer.model_dump().items()}
    metrics["hallucination.faithfulness"] = report.faithfulness_score
    metrics["hallucination.rate"] = float(
        any(c.verdict is not ClaimVerdict.SUPPORTED for c in report.claims)
    )
    if result.ragas:
        metrics |= {f"ragas.{k}": v for k, v in result.ragas.model_dump(exclude={"errors"}).items()}
    if result.judge:
        metrics["judge.mean_score"] = result.judge.mean_score
        severity = result.judge.hallucination_severity
        metrics["judge.serious_hallucination"] = float(severity in ("major", "critical"))
    usage = result.generation_usage
    metrics["cost.retrieval_latency_ms"] = result.retrieval_latency_ms
    metrics["cost.generation_latency_ms"] = result.generation_latency_ms
    metrics["cost.total_tokens"] = usage.prompt_tokens + usage.completion_tokens
    metrics["cost.estimated_usd"] = usage.estimated_cost_usd
    return metrics


def mean_metrics(rows: Sequence[dict[str, float | None]]) -> dict[str, float | None]:
    """Average each metric over the samples for which it is defined."""
    names = dict.fromkeys(name for row in rows for name in row)
    averages: dict[str, float | None] = {}
    for name in names:
        values = [v for row in rows if (v := row.get(name)) is not None]
        averages[name] = statistics.fmean(values) if values else None
    return averages
