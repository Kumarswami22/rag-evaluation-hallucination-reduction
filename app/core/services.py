"""Composition root: builds and shares the application's components."""

from __future__ import annotations

import threading
from functools import cached_property
from pathlib import Path

from app.core.config import PipelineConfig, Settings, load_pipelines, load_pricing
from app.core.exceptions import ConfigurationError
from app.embeddings.factory import Embedder, create_embedder
from app.evaluation.engine import EvaluationEngine
from app.evaluation.judge import LLMJudge
from app.evaluation.ragas_evaluator import ALL_METRICS, RagasEvaluator
from app.generation.llm import ChatModel, create_chat_model
from app.generation.pipeline import RagPipeline
from app.hallucination.detector import HallucinationDetector
from app.ingestion.knowledge_base import KnowledgeBase
from app.retrieval.reranker import CrossEncoderReranker, Reranker
from app.retrieval.retriever import Retriever
from app.tracking.tracer import Tracer


class Services:
    """Components are created on first use.

    The service therefore starts, and reports its health, before any provider is configured. A
    missing key surfaces as a clear error on the request that needs it.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        llm: ChatModel | None = None,
        judge_llm: ChatModel | None = None,
    ) -> None:
        self.settings = settings
        self.tracer = Tracer(settings)
        self.pipelines = load_pipelines(settings.pipeline_config_path)
        self.pricing = load_pricing(settings.pricing_config_path)
        self._injected = (embedder, llm, judge_llm)
        self._reranker = reranker or CrossEncoderReranker(settings)
        self._lock = threading.RLock()
        if settings.active_pipeline not in self.pipelines:
            raise ConfigurationError(
                f"ACTIVE_PIPELINE '{settings.active_pipeline}' is not defined in "
                f"{settings.pipeline_config_path}"
            )

    @property
    def active_pipeline(self) -> PipelineConfig:
        return self.pipelines[self.settings.active_pipeline]

    @cached_property
    def _embedder(self) -> Embedder:
        return self._injected[0] or create_embedder(self.settings)

    @cached_property
    def _llm(self) -> ChatModel:
        return self._injected[1] or create_chat_model(self.settings, self.tracer, self.pricing)

    @cached_property
    def _judge_llm(self) -> ChatModel:
        return self._injected[2] or create_chat_model(
            self.settings, self.tracer, self.pricing, judge=True
        )

    @cached_property
    def _knowledge_base(self) -> KnowledgeBase:
        return KnowledgeBase(self.settings.storage_dir, self._embedder)

    # The lock prevents two first requests from building two instances, which for the knowledge
    # base would mean two writers on the same files.
    @property
    def embedder(self) -> Embedder:
        with self._lock:
            return self._embedder

    @property
    def llm(self) -> ChatModel:
        with self._lock:
            return self._llm

    @property
    def judge_llm(self) -> ChatModel:
        with self._lock:
            return self._judge_llm

    @property
    def knowledge_base(self) -> KnowledgeBase:
        with self._lock:
            return self._knowledge_base

    @property
    def retriever(self) -> Retriever:
        return Retriever(self.embedder, self._reranker, self.tracer)

    @property
    def detector(self) -> HallucinationDetector:
        return HallucinationDetector(self.judge_llm, self.tracer)

    def rag(self, knowledge_base: KnowledgeBase | None = None) -> RagPipeline:
        kb = knowledge_base or self.knowledge_base
        return RagPipeline(kb, self.retriever, self.llm, self.tracer)

    def open_knowledge_base(self, root: Path) -> KnowledgeBase:
        """A separate collection, so evaluation documents never mix with uploaded ones."""
        return KnowledgeBase(root, self.embedder)

    def evaluation_engine(
        self,
        knowledge_base: KnowledgeBase,
        *,
        ragas_metrics: tuple[str, ...] = ALL_METRICS,
        relevancy_questions: int = 3,
        run_judge: bool = True,
    ) -> EvaluationEngine:
        ragas = None
        if ragas_metrics:
            ragas = RagasEvaluator(
                self.judge_llm, self.embedder, ragas_metrics, relevancy_questions
            )
        return EvaluationEngine(
            knowledge_base,
            self.retriever,
            self.rag(knowledge_base),
            self.detector,
            self.tracer,
            ragas=ragas,
            judge=LLMJudge(self.judge_llm) if run_judge else None,
        )
