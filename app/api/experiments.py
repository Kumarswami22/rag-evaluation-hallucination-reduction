"""Background execution of experiments started through the API."""

from __future__ import annotations

import logging
import threading

from app.core.config import load_yaml
from app.core.exceptions import ConfigurationError, ConflictError
from app.core.services import Services
from app.experiments.runner import ExperimentRunner, new_experiment
from app.experiments.store import ExperimentStore
from app.schemas.experiments import Experiment, ExperimentConfig, ExperimentRunRequest

logger = logging.getLogger(__name__)


class ExperimentManager:
    """Runs one experiment at a time, because they compete for the same models and files."""

    def __init__(self, services: Services) -> None:
        self._services = services
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.store = ExperimentStore(services.settings.reports_dir)

    def start(self, request: ExperimentRunRequest) -> Experiment:
        raw = load_yaml(self._services.settings.experiment_config_path)
        raw |= request.model_dump(mode="json", exclude_none=True)
        config = ExperimentConfig(**raw)
        with self._lock:
            if self._thread and self._thread.is_alive():
                raise ConflictError("An experiment is already running")
            # Fail here, with a useful status code, and not later in the background.
            _ = self._services.embedder
            if config.answer_stage.enabled:
                _ = self._services.llm, self._services.judge_llm
            experiment = new_experiment(self._services, config, "api")
            self.store.save(experiment)
            snapshot = experiment.model_copy(deep=True)
            self._thread = threading.Thread(
                target=self._run, args=(experiment,), name="experiment", daemon=True
            )
            self._thread.start()
        return snapshot

    def mark_interrupted(self) -> None:
        """Experiments of an earlier process can no longer finish. The CLI's are left alone."""
        for experiment in self.store.list():
            if experiment.status == "running" and experiment.source == "api":
                experiment.status = "interrupted"
                experiment.error = "The service stopped while the experiment was running"
                self.store.save(experiment)

    def shutdown(self) -> None:
        if self._thread and self._thread.is_alive():
            logger.warning("shutdown_with_running_experiment")

    def wait(self, timeout: float | None = None) -> None:
        if self._thread:
            self._thread.join(timeout)

    def _run(self, experiment: Experiment) -> None:
        try:
            ExperimentRunner(self._services).run(experiment)
        except ConfigurationError as exc:
            logger.error("experiment_misconfigured", extra={"error": str(exc)})
        except Exception:
            logger.exception("experiment_crashed")  # the runner has saved the failure
