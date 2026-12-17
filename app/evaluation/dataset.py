"""Loading and fingerprinting the evaluation dataset."""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

from app.core.config import stable_hash
from app.core.exceptions import ConfigurationError
from app.schemas.evaluation import EvalDataset, EvalSample


def load_dataset(path: Path) -> EvalDataset:
    try:
        return EvalDataset.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError) as exc:
        raise ConfigurationError(f"Cannot load evaluation dataset {path}: {exc}") from exc


def dataset_fingerprint(samples: list[EvalSample]) -> str:
    """Identifies the exact questions and labels, to prove two runs used the same ones."""
    return stable_hash([s.model_dump(mode="json") for s in samples])


def stratified_subset(samples: list[EvalSample], per_category: int | None) -> list[EvalSample]:
    """The first ``per_category`` samples of each category, in dataset order."""
    if per_category is None:
        return list(samples)
    taken: dict[str, int] = {}
    subset = []
    for sample in samples:
        if taken.get(sample.category, 0) < per_category:
            taken[sample.category] = taken.get(sample.category, 0) + 1
            subset.append(sample)
    return subset
