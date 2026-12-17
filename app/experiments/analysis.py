"""Scoring configurations and comparing them statistically."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from app.schemas.experiments import MetricComparison, Metrics, Objective

LOWER_IS_BETTER = frozenset(
    {
        "retrieval.context_tokens",
        "hallucination.rate",
        "judge.serious_hallucination",
        "cost.retrieval_latency_ms",
        "cost.generation_latency_ms",
        "cost.total_tokens",
        "cost.estimated_usd",
    }
)


def objective_score(metrics: Metrics, objective: Objective) -> float | None:
    """Weighted mean of the metrics that were computed, or None if none were."""
    present = {m: w for m, w in objective.weights.items() if metrics.get(m) is not None}
    total = sum(present.values())
    if not total:
        return None
    return sum((metrics[m] or 0.0) * w for m, w in present.items()) / total


def guardrail_violations(candidate: Metrics, baseline: Metrics, objective: Objective) -> list[str]:
    violations = []
    for metric, allowed in objective.max_drop.items():
        before, after = baseline.get(metric), candidate.get(metric)
        if before is None or after is None:
            continue
        if before - after > allowed + 1e-9:
            violations.append(f"{metric} fell from {before:.3f} to {after:.3f} (limit {allowed})")
    return violations


def compare(
    baseline: Sequence[Metrics],
    optimized: Sequence[Metrics],
    *,
    resamples: int = 10_000,
    seed: int = 0,
) -> list[MetricComparison]:
    """Compare two configurations sample by sample.

    Rows must be aligned: row i of both lists is the same question. Only questions for which a
    metric is defined in *both* runs are used, because otherwise the means would describe
    different questions. The interval is a paired percentile bootstrap with a fixed seed.
    """
    if len(baseline) != len(optimized):
        raise ValueError("Both runs must cover the same samples")
    names = dict.fromkeys(name for row in (*baseline, *optimized) for name in row)
    comparisons = []
    for name in names:
        pairs = [
            (b, o)
            for before, after in zip(baseline, optimized, strict=True)
            if (b := before.get(name)) is not None and (o := after.get(name)) is not None
        ]
        if not pairs:
            continue
        values = np.array(pairs, dtype=float)
        differences = values[:, 1] - values[:, 0]
        rng = np.random.default_rng(seed)
        picks = rng.integers(0, len(pairs), size=(resamples, len(pairs)))
        low, high = np.percentile(differences[picks].mean(axis=1), [2.5, 97.5])
        before_mean, after_mean = (float(v) for v in values.mean(axis=0))
        change = after_mean - before_mean
        comparisons.append(
            MetricComparison(
                metric=name,
                baseline=before_mean,
                optimized=after_mean,
                change=change,
                change_percent=100 * change / before_mean if before_mean else None,
                ci_low=float(low),
                ci_high=float(high),
                samples=len(pairs),
                higher_is_better=name not in LOWER_IS_BETTER,
                conclusive=bool(low > 0 or high < 0),
            )
        )
    return comparisons
