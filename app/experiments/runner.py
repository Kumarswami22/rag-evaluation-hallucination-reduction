"""Two-stage experiment runner: retrieval sweep, then end-to-end evaluation of finalists."""

from __future__ import annotations

import importlib.metadata
import logging
import statistics
import time
from collections import Counter
from datetime import UTC, datetime
from typing import Literal

import numpy as np

from app.core.config import PipelineConfig, RetrievalMode, stable_hash
from app.core.exceptions import ConfigurationError
from app.core.services import Services
from app.evaluation.dataset import dataset_fingerprint, load_dataset, stratified_subset
from app.evaluation.deterministic import retrieval_metrics
from app.evaluation.engine import EvaluationEngine, mean_metrics, sample_metrics
from app.experiments.analysis import compare, guardrail_violations, objective_score
from app.experiments.report import write_reports
from app.experiments.store import ExperimentStore
from app.generation.prompts import PROMPT_VERSION
from app.ingestion.knowledge_base import KnowledgeBase
from app.ingestion.store import write_atomic
from app.schemas.evaluation import EvalDataset, EvalSample, SampleResult
from app.schemas.experiments import (
    AnswerRun,
    Environment,
    Experiment,
    ExperimentConfig,
    Metrics,
    SweepRow,
)

logger = logging.getLogger(__name__)

Split = Literal["dev", "test"]
_PACKAGES = ("ragas", "llama-index-core", "faiss-cpu", "bm25s", "google-genai", "fastembed")


def new_experiment(
    services: Services, settings: ExperimentConfig, source: Literal["cli", "api"]
) -> Experiment:
    if settings.baseline not in services.pipelines:
        raise ConfigurationError(f"Unknown baseline pipeline '{settings.baseline}'")
    settings.grid.configurations()  # reject an invalid grid before any work starts
    now = datetime.now(UTC)
    return Experiment(
        experiment_id=f"{now:%Y%m%d-%H%M%S}-{stable_hash(settings.model_dump(mode='json'), 6)}",
        status="running",
        source=source,
        created_at=now,
        settings=settings,
        baseline=services.pipelines[settings.baseline],
    )


class ExperimentRunner:
    def __init__(self, services: Services) -> None:
        self._services = services
        self._settings = services.settings
        self.store = ExperimentStore(self._settings.reports_dir)

    def run(self, experiment: Experiment, sweep_from: str | None = None) -> Experiment:
        """Run to completion. Progress is saved as it goes; failures are recorded and re-raised.

        ``sweep_from`` names an earlier experiment whose retrieval sweep is reused, provided that
        it was made with the same grid, data and models.
        """
        try:
            self._run(experiment, sweep_from)
            experiment.status = "completed"
            self._progress(experiment, "completed")
            write_reports(experiment, self.store.directory(experiment.experiment_id))
        except BaseException as exc:
            experiment.status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            experiment.error = f"{type(exc).__name__}: {exc}"
            logger.error("experiment_failed", extra={"experiment_id": experiment.experiment_id})
            raise
        finally:
            experiment.finished_at = datetime.now(UTC)
            self.store.save(experiment)
            self._services.tracer.flush()
        return experiment

    def _run(self, experiment: Experiment, sweep_from: str | None) -> None:
        dataset = load_dataset(self._settings.dataset_path)
        kb = self._prepare_corpus(experiment)
        stage = experiment.settings.answer_stage
        experiment.environment = self._environment(experiment, dataset, kb)
        self.store.save(experiment)

        if sweep_from:
            experiment.sweep = self._reuse_sweep(experiment, sweep_from)
            experiment.sweep_source = sweep_from
        else:
            experiment.sweep = self._sweep(experiment, kb, dataset.samples)
        ranked = sorted(experiment.sweep, key=_sweep_order)
        candidates = [row.config for row in ranked if row.config != experiment.baseline]
        if not candidates:
            raise ConfigurationError("The grid holds no configuration other than the baseline")
        self.store.save(experiment)

        if not stage.enabled:
            experiment.winner = candidates[0]
            self._conclude_retrieval_only(experiment, kb, dataset.samples)
            return

        engine = self._services.evaluation_engine(
            kb,
            ragas_metrics=tuple(stage.ragas_metrics),
            relevancy_questions=stage.relevancy_questions,
            run_judge=stage.judge,
        )
        finalists = candidates[: stage.finalists]
        experiment.winner = finalists[0]
        if len(finalists) > 1:
            self._select_finalist(experiment, engine, kb, dataset.samples, finalists)
        self._confirm_on_test(experiment, engine, kb, dataset.samples)

    # --- Stage 1 -----------------------------------------------------------------------------

    def _prepare_corpus(self, experiment: Experiment) -> KnowledgeBase:
        """Open the evaluation collection and bring it in line with the documents folder."""
        folder = self._settings.dataset_documents_dir
        files = sorted(p for p in folder.iterdir() if p.is_file()) if folder.is_dir() else []
        if not files:
            raise ConfigurationError(f"No evaluation documents in {folder}")
        self._progress(experiment, f"loading {len(files)} documents")
        kb = self._services.open_knowledge_base(self._settings.storage_dir / "evaluation")
        current = {kb.store.add(path.name, path.read_bytes())[0].document_id for path in files}
        for record in kb.store.list():
            if record.document_id not in current:
                kb.delete(record.document_id)
        return kb

    def _reuse_sweep(self, experiment: Experiment, source_id: str) -> list[SweepRow]:
        source = self.store.load(source_id)

        def conditions(e: Experiment) -> object:
            environment = (
                e.environment.model_dump(
                    include={
                        "embedding_model",
                        "reranker_model",
                        "dataset_fingerprint",
                        "corpus_fingerprint",
                        "packages",
                    }
                )
                if e.environment
                else None
            )
            return environment, e.baseline, e.settings.grid, e.settings.retrieval_objective

        if not source.sweep or conditions(source) != conditions(experiment):
            raise ConfigurationError(
                f"Cannot reuse the sweep of {source_id}: its grid, data or models differ"
            )
        return source.sweep

    def _warm_up(self, kb: KnowledgeBase, sample: EvalSample, config: PipelineConfig) -> None:
        """One untimed query, so that loading models is not counted as latency."""
        self._services.retriever.rank(kb.index(config.index), sample.question, config)

    def _sweep(
        self, experiment: Experiment, kb: KnowledgeBase, samples: list[EvalSample]
    ) -> list[SweepRow]:
        """Score the retrieval of every configuration.

        Configurations that differ only in ``top_k`` share one ranking, cut at different depths.
        """
        samples = [s for s in samples if s.evidence]
        embedder, retriever = self._services.embedder, self._services.retriever
        configs = list(
            dict.fromkeys([experiment.baseline, *experiment.settings.grid.configurations()])
        )
        groups: dict[PipelineConfig, list[PipelineConfig]] = {}
        for config in configs:
            groups.setdefault(config.model_copy(update={"top_k": 1}), []).append(config)

        vectors: dict[str, tuple[np.ndarray, float]] = {}
        if any(c.mode is not RetrievalMode.BM25 for c in groups):
            for sample in samples:
                started = time.perf_counter()
                embedded = embedder.embed_query(sample.question)
                vectors[sample.id] = (embedded, (time.perf_counter() - started) * 1000)

        rows = []
        for number, (shared, members) in enumerate(groups.items(), start=1):
            name = shared.label.rsplit(" ", 1)[0]
            self._progress(experiment, f"sweep {number}/{len(groups)}: {name}")
            kb.ingest(shared.index)
            index = kb.index(shared.index)
            metrics: dict[PipelineConfig, dict[Split, list[Metrics]]] = {
                c: {"dev": [], "test": []} for c in members
            }
            for sample in samples:
                vector: np.ndarray | None = None
                embed_ms = 0.0
                if shared.mode is not RetrievalMode.BM25:
                    vector, embed_ms = vectors[sample.id]
                started = time.perf_counter()
                ranked = retriever.rank(index, sample.question, shared, vector)
                latency = (time.perf_counter() - started) * 1000 + embed_ms
                for config in members:
                    scores = retrieval_metrics(sample, ranked[: config.top_k])
                    metrics[config][sample.split].append(
                        {f"retrieval.{k}": v for k, v in scores.model_dump().items()}
                        | {"cost.retrieval_latency_ms": latency}
                    )
            for config in members:
                dev = mean_metrics(metrics[config]["dev"])
                rows.append(
                    SweepRow(
                        label=config.label,
                        config=config,
                        dev=dev,
                        test=mean_metrics(metrics[config]["test"]),
                        objective=objective_score(dev, experiment.settings.retrieval_objective),
                    )
                )
        return rows

    # --- Stage 2 -----------------------------------------------------------------------------

    def _select_finalist(
        self,
        experiment: Experiment,
        engine: EvaluationEngine,
        kb: KnowledgeBase,
        samples: list[EvalSample],
        finalists: list[PipelineConfig],
    ) -> None:
        objective = experiment.settings.answer_objective
        baseline = self._evaluate(experiment, engine, kb, samples, experiment.baseline, "dev")
        runs = [self._evaluate(experiment, engine, kb, samples, c, "dev") for c in finalists]
        for run in runs:
            run.violations = guardrail_violations(run.metrics, baseline.metrics, objective)
        # Prefer candidates within the guardrails; among them, the highest objective.
        best = max(runs, key=lambda r: (not r.violations, r.objective or 0.0))
        experiment.winner = best.config

    def _confirm_on_test(
        self,
        experiment: Experiment,
        engine: EvaluationEngine,
        kb: KnowledgeBase,
        samples: list[EvalSample],
    ) -> None:
        assert experiment.winner is not None
        objective = experiment.settings.answer_objective
        baseline = self._evaluate(experiment, engine, kb, samples, experiment.baseline, "test")
        winner = self._evaluate(experiment, engine, kb, samples, experiment.winner, "test")
        winner.violations = guardrail_violations(winner.metrics, baseline.metrics, objective)
        experiment.comparison = compare(
            [sample_metrics(r) for r in baseline.results],
            [sample_metrics(r) for r in winner.results],
        )
        self._recommend(experiment, baseline.objective, winner.objective, winner.violations)

    def _conclude_retrieval_only(
        self, experiment: Experiment, kb: KnowledgeBase, samples: list[EvalSample]
    ) -> None:
        """Compare retrieval on the test split when no answers are generated."""
        assert experiment.winner is not None
        test = [s for s in samples if s.split == "test" and s.evidence]
        rows: list[list[Metrics]] = []
        for config in (experiment.baseline, experiment.winner):
            metrics: list[Metrics] = []
            self._warm_up(kb, test[0], config)
            for sample in test:
                chunks, latency = self._services.retriever.retrieve(
                    kb.index(config.index), sample.question, config
                )
                scores = retrieval_metrics(sample, chunks).model_dump()
                metrics.append(
                    {f"retrieval.{k}": v for k, v in scores.items()}
                    | {"cost.retrieval_latency_ms": latency}
                )
            rows.append(metrics)
        experiment.comparison = compare(*rows)
        objective = experiment.settings.retrieval_objective
        before, after = (mean_metrics(r) for r in rows)
        self._recommend(
            experiment,
            objective_score(before, objective),
            objective_score(after, objective),
            guardrail_violations(after, before, experiment.settings.answer_objective),
        )

    def _recommend(
        self,
        experiment: Experiment,
        baseline: float | None,
        winner: float | None,
        violations: list[str],
    ) -> None:
        assert experiment.winner is not None
        scores = f"objective {winner or 0:.3f} against {baseline or 0:.3f} on the test split"
        if violations:
            experiment.recommended = experiment.baseline
            reason = f"Keep the baseline. {experiment.winner.label} broke a guardrail: "
            experiment.recommendation = reason + "; ".join(violations)
        elif (winner or 0) <= (baseline or 0):
            experiment.recommended = experiment.baseline
            experiment.recommendation = (
                f"Keep the baseline. {experiment.winner.label} was best on dev but did not beat "
                f"it on held-out questions ({scores})."
            )
        else:
            experiment.recommended = experiment.winner
            experiment.recommendation = f"Use {experiment.winner.label}: {scores}."

    def _evaluate(
        self,
        experiment: Experiment,
        engine: EvaluationEngine,
        kb: KnowledgeBase,
        samples: list[EvalSample],
        config: PipelineConfig,
        split: Split,
    ) -> AnswerRun:
        stage = experiment.settings.answer_stage
        chosen = stratified_subset(
            [s for s in samples if s.split == split], stage.samples_per_category
        )
        if not chosen:
            raise ConfigurationError(f"The dataset has no '{split}' samples")
        kb.ingest(config.index)
        self._warm_up(kb, chosen[0], config)
        metadata = {
            "experiment_id": experiment.experiment_id,
            "split": split,
            **config.model_dump(mode="json"),
        }
        results = []
        with self._services.tracer.span(f"experiment {config.label}", metadata=metadata) as span:
            for number, sample in enumerate(chosen, start=1):
                self._progress(
                    experiment, f"{split} {config.label}: question {number}/{len(chosen)}"
                )
                results.append(self._evaluate_cached(experiment, engine, sample, config))
            rows = [sample_metrics(r) for r in results]
            metrics = mean_metrics(rows)
            for name in ("cost.retrieval_latency_ms", "cost.generation_latency_ms"):
                values = [v for row in rows if (v := row[name]) is not None]
                metrics[name.replace("_ms", "_p95_ms")] = float(np.percentile(values, 95))
                metrics[name.replace("_ms", "_median_ms")] = statistics.median(values)
            span.end(dict(metrics))
        self._services.tracer.score(span.run_id, metrics)
        run = AnswerRun(
            label=config.label,
            config=config,
            split=split,
            metrics=metrics,
            objective=objective_score(metrics, experiment.settings.answer_objective),
            diagnoses=dict(Counter(r.diagnosis.cause for r in results)),
            results=results,
        )
        experiment.answer_runs.append(run)
        self.store.save(experiment)
        return run

    def _evaluate_cached(
        self,
        experiment: Experiment,
        engine: EvaluationEngine,
        sample: EvalSample,
        config: PipelineConfig,
    ) -> SampleResult:
        """Reuse an identical earlier evaluation, so an interrupted run can resume.

        The key covers everything that can change the result. Latency and token counts in a
        cached result are those measured when it was first computed.
        """
        assert experiment.environment is not None
        stage = experiment.settings.answer_stage
        key = stable_hash(
            {
                "config": config.model_dump(mode="json"),
                "sample": sample.model_dump(mode="json"),
                "environment": experiment.environment.model_dump(
                    exclude={"dataset", "dataset_fingerprint"}
                ),
                "max_tokens": self._settings.llm_max_output_tokens,
                "context_window": self._settings.ollama_context_window,
                "thinking": self._settings.gemini_thinking_budget,
                "stage": stage.model_dump(
                    include={"judge", "ragas_metrics", "relevancy_questions"}
                ),
            },
            length=24,
        )
        path = self._settings.storage_dir / "evaluation" / "results" / f"{key}.json"
        if path.exists():
            return SampleResult.model_validate_json(path.read_text(encoding="utf-8"))
        result = engine.evaluate(sample, config)
        if not result.judge_error and not (result.ragas and result.ragas.errors):
            write_atomic(path, result.model_dump_json())
        return result

    # --- Shared ------------------------------------------------------------------------------

    def _environment(
        self, experiment: Experiment, dataset: EvalDataset, kb: KnowledgeBase
    ) -> Environment:
        uses_llm = experiment.settings.answer_stage.enabled
        documents = [r.content_sha256 for r in kb.store.list()]
        return Environment(
            answer_model=self._services.llm.name if uses_llm else None,
            judge_model=self._services.judge_llm.name if uses_llm else None,
            embedding_model=self._services.embedder.name,
            reranker_model=self._settings.reranker_model,
            temperature=self._settings.llm_temperature,
            prompt_version=PROMPT_VERSION,
            dataset=f"{dataset.name} {dataset.version}",
            dataset_fingerprint=dataset_fingerprint(dataset.samples),
            corpus_fingerprint=stable_hash(sorted(documents)),
            documents=len(documents),
            packages={name: importlib.metadata.version(name) for name in _PACKAGES},
        )

    def _progress(self, experiment: Experiment, message: str) -> None:
        experiment.progress = message
        logger.info(
            "experiment_progress",
            extra={"experiment_id": experiment.experiment_id, "progress": message},
        )
        self.store.save(experiment)


def _sweep_order(row: SweepRow) -> tuple[float, float, str]:
    """Best objective first; ties go to less context, then to the label for determinism."""
    tokens = row.dev.get("retrieval.context_tokens") or 0.0
    return (-round(row.objective or 0.0, 6), tokens, row.label)
