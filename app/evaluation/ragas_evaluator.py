"""RAGAS metrics running on the application's own model and embedding providers."""

from __future__ import annotations

import os

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # read by ragas when it is imported

import asyncio
import logging
import math
from collections.abc import Sequence
from typing import Any, TypeVar

from pydantic import BaseModel
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms.base import InstructorBaseRagasLLM
from ragas.metrics.collections import (
    AnswerCorrectness,
    AnswerRelevancy,
    ContextPrecisionWithReference,
    ContextRecall,
    ContextRelevance,
    Faithfulness,
)

from app.core.exceptions import ConfigurationError, RagError
from app.embeddings.factory import Embedder
from app.generation.llm import ChatModel
from app.generation.pipeline import strip_citations
from app.schemas.evaluation import EvalSample, RagasScores

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

ALL_METRICS = (
    "faithfulness",
    "answer_relevancy",
    "answer_correctness",
    "context_precision",
    "context_recall",
    "context_relevancy",
)


class _RagasLLM(InstructorBaseRagasLLM):
    """Routes RAGAS prompts through ``ChatModel`` for shared limits, tracing and usage.

    Calls run in a worker thread because LlamaIndex's Gemini client starts its own event loop,
    which is not allowed inside RAGAS's running one.
    """

    def __init__(self, model: ChatModel) -> None:
        self._model = model

    def generate(self, prompt: str, response_model: type[T]) -> T:
        return self._model.complete_structured(prompt, response_model)

    async def agenerate(self, prompt: str, response_model: type[T]) -> T:
        return await asyncio.to_thread(self.generate, prompt, response_model)


class _RagasEmbeddings(BaseRagasEmbedding):
    def __init__(self, embedder: Embedder) -> None:
        super().__init__()
        self._embedder = embedder

    def embed_text(self, text: str, **kwargs: Any) -> list[float]:
        return [float(x) for x in self._embedder.embed_query(text)]

    async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
        return await asyncio.to_thread(self.embed_text, text)


class RagasEvaluator:
    """Scores one answer with the selected RAGAS metrics.

    A metric is skipped (None) when it is undefined for the sample: faithfulness needs an answer
    that makes claims, answer relevancy needs a question that can be answered, and the
    reference-based metrics need a ground truth.
    """

    def __init__(
        self,
        llm: ChatModel,
        embedder: Embedder,
        metrics: Sequence[str] = ALL_METRICS,
        relevancy_questions: int = 3,
    ) -> None:
        if unknown := set(metrics) - set(ALL_METRICS):
            raise ConfigurationError(f"Unknown RAGAS metrics: {', '.join(sorted(unknown))}")
        self.metrics = tuple(metrics)
        model, embeddings = _RagasLLM(llm), _RagasEmbeddings(embedder)
        self._scorers: dict[str, Any] = {
            "faithfulness": Faithfulness(llm=model),
            "answer_relevancy": AnswerRelevancy(
                llm=model, embeddings=embeddings, strictness=relevancy_questions
            ),
            "answer_correctness": AnswerCorrectness(llm=model, embeddings=embeddings),
            "context_precision": ContextPrecisionWithReference(llm=model),
            "context_recall": ContextRecall(llm=model),
            "context_relevancy": ContextRelevance(llm=model),
        }

    def evaluate(
        self, sample: EvalSample, answer: str, abstained: bool, contexts: list[str]
    ) -> RagasScores:
        # RAGAS would turn a marker such as [1] into a claim of its own and mark it unsupported.
        return asyncio.run(self._evaluate(sample, strip_citations(answer), abstained, contexts))

    async def _evaluate(
        self, sample: EvalSample, answer: str, abstained: bool, contexts: list[str]
    ) -> RagasScores:
        scores = RagasScores()
        question, truth = sample.question, sample.ground_truth
        arguments: dict[str, dict[str, Any]] = {}
        if contexts and not abstained:
            arguments["faithfulness"] = {
                "user_input": question,
                "response": answer,
                "retrieved_contexts": contexts,
            }
        if sample.answerability != "unanswerable":
            arguments["answer_relevancy"] = {"user_input": question, "response": answer}
        if truth:
            arguments["answer_correctness"] = {
                "user_input": question,
                "response": answer,
                "reference": truth,
            }
        if truth and contexts:
            with_reference = {
                "user_input": question,
                "reference": truth,
                "retrieved_contexts": contexts,
            }
            arguments["context_precision"] = arguments["context_recall"] = with_reference
        if contexts:
            arguments["context_relevancy"] = {
                "user_input": question,
                "retrieved_contexts": contexts,
            }
        for name in self.metrics:
            if name not in arguments:
                continue
            try:
                value = float((await self._scorers[name].ascore(**arguments[name])).value)
            except ConfigurationError:
                raise  # a bad key or missing model would fail every metric
            except (RagError, ValueError, IndexError) as exc:
                # One metric failing must not discard the others, but it must be visible.
                logger.warning("ragas_metric_failed", extra={"metric": name, "error": str(exc)})
                scores.errors[name] = str(exc)
                continue
            setattr(scores, name, None if math.isnan(value) else value)
        return scores
