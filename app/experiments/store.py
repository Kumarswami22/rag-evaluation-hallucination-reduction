"""Experiment results as JSON files."""

from __future__ import annotations

import re
from pathlib import Path

from app.core.exceptions import NotFoundError
from app.ingestion.store import write_atomic
from app.schemas.experiments import Experiment

_ID = re.compile(r"^[A-Za-z0-9_-]+$")


class ExperimentStore:
    def __init__(self, reports_dir: Path) -> None:
        self._root = reports_dir / "experiments"

    def directory(self, experiment_id: str) -> Path:
        if not _ID.match(experiment_id):  # the ID comes from a URL and becomes a path
            raise NotFoundError(f"No experiment with ID '{experiment_id}'")
        return self._root / experiment_id

    def save(self, experiment: Experiment) -> None:
        path = self.directory(experiment.experiment_id) / "experiment.json"
        write_atomic(path, experiment.model_dump_json(indent=2))

    def load(self, experiment_id: str) -> Experiment:
        path = self.directory(experiment_id) / "experiment.json"
        if not path.exists():
            raise NotFoundError(f"No experiment with ID '{experiment_id}'")
        return Experiment.model_validate_json(path.read_text(encoding="utf-8"))

    def list(self) -> list[Experiment]:
        paths = self._root.glob("*/experiment.json")
        experiments = [Experiment.model_validate_json(p.read_text(encoding="utf-8")) for p in paths]
        return sorted(experiments, key=lambda e: e.created_at, reverse=True)
