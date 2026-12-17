"""Markdown, CSV and chart reports. Every number is read from an ``Experiment`` object."""

from __future__ import annotations

import csv
import io
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # reports are written by servers and scripts without a display

from matplotlib import pyplot as plt
from matplotlib.axes import Axes

from app.ingestion.store import write_atomic
from app.schemas.experiments import AnswerRun, Experiment, MetricComparison, SweepRow

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BASELINE_COLOR, OPTIMIZED_COLOR = "#257de0", "#f47230"
STRATEGY_COLORS = {
    "vector": "#257de0",
    "bm25": "#f47230",
    "hybrid": "#00b894",
    "hybrid+rerank": "#f2a600",
}

METRIC_NAMES = {
    "retrieval.context_recall": "Context recall",
    "retrieval.context_precision": "Context precision",
    "retrieval.hit_rate": "Hit rate",
    "retrieval.mrr": "Mean reciprocal rank",
    "retrieval.document_recall": "Document recall",
    "retrieval.context_tokens": "Context size (tokens, approx.)",
    "answer.key_fact_recall": "Key facts stated",
    "answer.abstention_correct": "Correct decision to answer or decline",
    "answer.citation_validity": "Citation validity",
    "answer.claim_support_rate": "Claim support (deterministic)",
    "hallucination.faithfulness": "Claim faithfulness (combined)",
    "hallucination.rate": "Answers with an unsupported claim",
    "ragas.faithfulness": "RAGAS faithfulness",
    "ragas.answer_relevancy": "RAGAS answer relevancy",
    "ragas.answer_correctness": "RAGAS answer correctness",
    "ragas.context_precision": "RAGAS context precision",
    "ragas.context_recall": "RAGAS context recall",
    "ragas.context_relevancy": "RAGAS context relevancy",
    "judge.mean_score": "Judge: mean score",
    "judge.serious_hallucination": "Judge: major or critical hallucination",
    "cost.retrieval_latency_ms": "Retrieval latency (ms)",
    "cost.generation_latency_ms": "Generation latency (ms)",
    "cost.total_tokens": "Tokens per answer",
    "cost.estimated_usd": "Estimated cost per answer (USD)",
}
LATENCIES = {"cost.retrieval_latency_ms", "cost.generation_latency_ms"}
METHODS = {
    "retrieval": "labels",
    "answer": "labels and rules",
    "hallucination": "rules + model",
    "ragas": "model",
    "judge": "model",
    "cost": "measured",
}


def write_reports(experiment: Experiment, directory: Path) -> None:
    """Write every report for a completed experiment into ``directory``."""
    charts = {}
    if experiment.sweep:
        write_atomic(directory / "sweep.csv", _sweep_csv(experiment.sweep))
        if _sweep_chart(experiment, directory / "retrieval_sweep.png"):
            charts["sweep"] = "retrieval_sweep.png"
    if experiment.comparison:
        write_atomic(directory / "comparison.csv", _comparison_csv(experiment.comparison))
        _comparison_chart(experiment, directory / "comparison.png")
        charts["comparison"] = "comparison.png"
    test_runs = [r for r in experiment.answer_runs if r.split == "test"]
    for name, run in zip(("baseline", "optimized"), test_runs, strict=False):
        write_atomic(directory / f"{name}_evaluation.md", _run_report(experiment, run, name))
    write_atomic(directory / "report.md", _main_report(experiment, test_runs, charts))


# --- Markdown --------------------------------------------------------------------------------


def _main_report(
    experiment: Experiment, test_runs: Sequence[AnswerRun], charts: dict[str, str]
) -> str:
    env = experiment.environment
    winner = experiment.winner
    lines = [f"# Experiment {experiment.experiment_id}", "", experiment.recommendation, ""]
    if env:
        lines += [
            *_table(
                ["Setting", "Value"],
                [
                    ["Baseline", experiment.baseline.label],
                    ["Candidate (best on dev)", winner.label if winner else "none"],
                    ["Answer model", env.answer_model or "not used"],
                    ["Judge model", env.judge_model or "not used"],
                    ["Embedding model", env.embedding_model],
                    ["Reranker", env.reranker_model],
                    ["Dataset", f"{env.dataset} (`{env.dataset_fingerprint}`)"],
                    ["Documents", f"{env.documents} (`{env.corpus_fingerprint}`)"],
                    ["Run at", f"{experiment.created_at:%Y-%m-%d %H:%M} UTC"],
                ],
            ),
            "",
        ]
        if env.judge_model and env.judge_model == env.answer_model:
            lines += [
                "> The answer model also acted as judge. Models tend to rate their own answers "
                "favourably, so treat the model-based scores as relative, not absolute.",
                "",
            ]

    if experiment.comparison:
        sizes = {c.samples for c in experiment.comparison}
        lines += [
            "## Baseline and candidate on the test split",
            "",
            "These questions were not used to choose the candidate. The interval is a 95% paired "
            "bootstrap of the change. If it includes zero, the data does not show a difference. "
            "Latency is listed but not judged: the runs happened one after the other, so other "
            "load on the machine affects them differently.",
            "",
        ]
        if max(sizes) < 30:
            lines += [
                f"> Small sample: at most {max(sizes)} questions per metric. Only large "
                "differences can be detected.",
                "",
            ]
        lines += _comparison_table(experiment.comparison)
        lines += ["", f"![Baseline and candidate]({charts['comparison']})", ""]

    if experiment.sweep:
        lines += _sweep_section(experiment, charts)
    if test_runs:
        lines += _hallucination_section(test_runs)
        lines += _latency_section(test_runs)
    lines += _changes_section(experiment)
    return "\n".join(lines) + "\n"


def _comparison_table(comparison: Sequence[MetricComparison]) -> list[str]:
    rows = []
    for c in comparison:
        better = (c.change > 0) == c.higher_is_better
        verdict = "no clear difference"
        if c.metric in LATENCIES:
            verdict = "not judged"  # depends on what else the machine was doing
        elif c.conclusive:
            verdict = "better" if better else "worse"
        percent = "n/a" if c.change_percent is None else f"{c.change_percent:+.1f}%"
        rows.append(
            [
                _name(c.metric),
                METHODS[c.metric.split(".")[0]],
                _number(c.baseline),
                _number(c.optimized),
                percent,
                f"{_number(c.ci_low, True)} to {_number(c.ci_high, True)}",
                str(c.samples),
                verdict,
            ]
        )
    header = ["Metric", "Source", "Baseline", "Candidate", "Change", "95% interval", "n", "Result"]
    return _table(header, rows)


def _sweep_section(experiment: Experiment, charts: dict[str, str]) -> list[str]:
    ranked = sorted(experiment.sweep, key=lambda r: -(r.objective or 0))
    baseline = next(r for r in experiment.sweep if r.config == experiment.baseline)
    position = ranked.index(baseline) + 1
    lines = [
        "## Retrieval sweep",
        "",
        f"{len(ranked)} configurations, scored against labelled evidence without a language "
        f"model and ranked on the dev split. The baseline is number {position}. "
        "All rows are in `sweep.csv`.",
        "",
        "### Best configuration of each strategy",
        "",
    ]
    best: dict[str, SweepRow] = {}
    for row in ranked:
        best.setdefault(_strategy(row), row)
    header = ["Configuration", "Dev score", "Dev recall", "Dev precision"]
    header += ["Test recall", "Test precision", "Context tokens", "Latency (ms)"]
    lines += _table(header, [_sweep_cells(r) for r in best.values()])
    lines += ["", "### Top ten and baseline", ""]
    top = ranked[:10] if baseline in ranked[:10] else [*ranked[:10], baseline]
    lines += _table(header, [_sweep_cells(r) for r in top])
    if "sweep" in charts:
        lines += [
            "",
            f"![Retrieval sweep]({charts['sweep']})",
            "",
            "Lines that coincide hide each other: where a strategy seems to be missing, it has the "
            "same value as a visible one.",
        ]
    return [*lines, ""]


def _sweep_cells(row: SweepRow) -> list[str]:
    return [
        row.label,
        _number(row.objective),
        _number(row.dev.get("retrieval.context_recall")),
        _number(row.dev.get("retrieval.context_precision")),
        _number(row.test.get("retrieval.context_recall")),
        _number(row.test.get("retrieval.context_precision")),
        _number(row.test.get("retrieval.context_tokens")),
        _number(row.test.get("cost.retrieval_latency_ms")),
    ]


def _hallucination_section(runs: Sequence[AnswerRun]) -> list[str]:
    causes = sorted({cause for run in runs for cause in run.diagnoses})
    rows = [
        [cause.replace("_", " "), *(str(r.diagnoses.get(cause, 0)) for r in runs)]
        for cause in causes
    ]
    names = ["Baseline", "Candidate"][: len(runs)]
    lines = [
        "## Why answers failed",
        "",
        "Each question is assigned the earliest pipeline stage that failed.",
        "",
        *_table(["Diagnosis", *names], rows),
        "",
        "### Unsupported or contradicted claims",
        "",
    ]
    rows = [
        [name, r.sample_id, _cell(c.claim), c.verdict.value]
        for name, run in zip(names, runs, strict=True)
        for r in run.results
        for c in r.hallucination.claims
        if c.verdict.value != "supported"
    ]
    lines += _table(["Run", "Question", "Claim", "Verdict"], rows) if rows else ["None."]
    return [*lines, ""]


def _latency_section(runs: Sequence[AnswerRun]) -> list[str]:
    rows = []
    for name, run in zip(("Baseline", "Candidate"), runs, strict=False):
        m = run.metrics
        rows.append(
            [
                name,
                _number(m.get("cost.retrieval_latency_median_ms")),
                _number(m.get("cost.retrieval_latency_p95_ms")),
                _number(m.get("cost.generation_latency_median_ms")),
                _number(m.get("cost.generation_latency_p95_ms")),
                _number(m.get("cost.total_tokens")),
                _number(m.get("cost.estimated_usd")),
            ]
        )
    header = ["Run", "Retrieval median (ms)", "Retrieval p95", "Generation median (ms)"]
    header += ["Generation p95", "Tokens per answer", "Cost per answer (USD)"]
    return ["## Latency and cost", "", *_table(header, rows), ""]


def _changes_section(experiment: Experiment) -> list[str]:
    if experiment.winner is None:
        return []
    before = experiment.baseline.model_dump(mode="json")
    after = experiment.winner.model_dump(mode="json")
    unused = (
        set() if experiment.winner.mode == "hybrid" else {"bm25_weight", "vector_weight", "rrf_k"}
    )
    rows = [
        [f"`{key}`", str(before[key]), str(after[key])]
        for key in before
        if before[key] != after[key] and key not in unused
    ]
    return [
        "## What the candidate changes",
        "",
        *_table(["Parameter", "Baseline", "Candidate"], rows),
        "",
        "The comparison covers all of these changes together. Use the sweep to see the effect of "
        "one parameter while the others stay fixed.",
    ]


def _run_report(experiment: Experiment, run: AnswerRun, name: str) -> str:
    """Per-question results of one pipeline."""
    metrics = [
        [_name(k), METHODS[k.split(".")[0]], _number(v)]
        for k, v in run.metrics.items()
        if v is not None and k in METRIC_NAMES
    ]
    rows = [
        [
            r.sample_id,
            _cell(r.question),
            _cell(r.answer),
            _cell(r.ground_truth or "(not answerable)"),
            r.hallucination.status.value.replace("_", " "),
            r.diagnosis.cause.replace("_", " "),
        ]
        for r in run.results
    ]
    header = ["ID", "Question", "Answer", "Expected", "Grounding", "Diagnosis"]
    lines = [
        f"# {name.capitalize()} evaluation: {run.label}",
        "",
        f"Experiment {experiment.experiment_id}, {run.split} split, {len(run.results)} questions.",
        "",
        *_table(["Metric", "Source", "Mean"], metrics),
        "",
        "## Questions",
        "",
        *_table(header, rows),
    ]
    return "\n".join(lines) + "\n"


def _table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *("| " + " | ".join(row) + " |" for row in rows),
    ]


def _cell(text: str, limit: int = 220) -> str:
    text = " ".join(text.split()).replace("|", "\\|")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _name(metric: str) -> str:
    return METRIC_NAMES.get(metric, metric)


def _number(value: float | None, signed: bool = False) -> str:
    if value is None:
        return "n/a"
    sign = "+" if signed else ""
    if abs(value) >= 100:
        return f"{value:{sign},.0f}"
    return f"{value:{sign}.1f}" if abs(value) >= 10 else f"{value:{sign}.3f}"


def _strategy(row: SweepRow) -> str:
    return f"{row.config.mode}{'+rerank' if row.config.rerank else ''}"


# --- CSV -------------------------------------------------------------------------------------


def _csv(header: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buffer.getvalue()


def _sweep_csv(sweep: Sequence[SweepRow]) -> str:
    config_names = list(type(sweep[0].config).model_fields)
    metrics = list(sweep[0].dev)
    header = [
        *config_names,
        "dev_objective",
        *(f"{s}.{m}" for s in ("dev", "test") for m in metrics),
    ]
    rows = (
        [
            *row.config.model_dump(mode="json").values(),
            row.objective,
            *(row.dev.get(m) for m in metrics),
            *(row.test.get(m) for m in metrics),
        ]
        for row in sweep
    )
    return _csv(header, rows)


def _comparison_csv(comparison: Sequence[MetricComparison]) -> str:
    return _csv(
        list(MetricComparison.model_fields), (list(c.model_dump().values()) for c in comparison)
    )


# --- Charts ----------------------------------------------------------------------------------


def _style(axes: Axes, grid_axis: Any) -> None:
    for side in ("top", "right", "left", "bottom"):
        axes.spines[side].set_visible(False)
    axes.grid(axis=grid_axis, color=GRID, linewidth=1)
    axes.set_axisbelow(True)
    axes.tick_params(length=0, colors=MUTED, labelsize=9)


def _sweep_chart(experiment: Experiment, path: Path) -> bool:
    """Recall and precision by top-k, one column per chunk size, at the smallest overlap."""
    grid = experiment.settings.grid
    if len(grid.top_k) < 2:
        return False
    metrics = ["retrieval.context_recall", "retrieval.context_precision"]
    figure, panels = plt.subplots(
        2,
        len(grid.chunk_sizes),
        figsize=(2.9 * len(grid.chunk_sizes) + 0.8, 6),
        sharex=True,
        sharey="row",
        squeeze=False,
    )
    ratio = min(grid.overlap_ratios)
    ticks = sorted(grid.top_k)
    for column, size in enumerate(grid.chunk_sizes):
        overlap = round(size * ratio)
        for line, metric in enumerate(metrics):
            axes = panels[line][column]
            for strategy, color in STRATEGY_COLORS.items():
                points = sorted(
                    (r.config.top_k, r.test[metric])
                    for r in experiment.sweep
                    if (r.config.chunk_size, r.config.chunk_overlap) == (size, overlap)
                    and _strategy(r) == strategy
                )
                if points:
                    axes.plot(
                        *zip(*points, strict=True),
                        color=color,
                        linewidth=2,
                        marker="o",
                        markersize=7,
                        markeredgecolor="white",
                        markeredgewidth=1.5,
                        label=strategy,
                        clip_on=False,
                    )
            _style(axes, "y")
            axes.set_xticks(ticks)
            if line == 0:
                axes.set_title(f"{size} tokens", fontsize=10, color=INK)
            if column == 0:
                axes.set_ylabel(_name(metric), fontsize=10, color=INK)
    handles, labels = panels[0][0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0.05, 0.945),
        ncols=4,
        frameon=False,
        fontsize=9,
    )
    figure.suptitle(
        "Retrieval quality by chunk size and top-k (test split)",
        x=0.055, y=0.985, ha="left", fontsize=12, color=INK,
    )  # fmt: skip
    figure.supxlabel("Chunks retrieved (top-k)", fontsize=10, color=INK)
    figure.tight_layout(rect=(0, 0, 1, 0.91))
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)
    return True


def _comparison_chart(experiment: Experiment, path: Path) -> None:
    """Scores from 0 to 1 in one panel; context size and latency each on their own scale."""
    scores = [
        c
        for c in experiment.comparison
        if not c.metric.startswith("cost.") and c.metric != "retrieval.context_tokens"
    ]
    measures = [
        c
        for c in experiment.comparison
        if c.metric
        in ("retrieval.context_tokens", "cost.retrieval_latency_ms", "cost.generation_latency_ms")
    ]
    heights = [0.52 * len(scores) + 0.6, 1.5]
    figure = plt.figure(figsize=(9.5, sum(heights) + 1.5))
    grid = figure.add_gridspec(2, max(len(measures), 1), height_ratios=heights)
    _paired_bars(figure.add_subplot(grid[0, :]), scores, maximum=1.0)
    for column, measure in enumerate(measures):
        axes = figure.add_subplot(grid[1, column])
        _paired_bars(axes, [measure], maximum=None)
        axes.set_yticks([])
        axes.set_xticks([])
        axes.grid(False)
        axes.set_ylim(0.9, -0.9)
        title = _name(measure.metric).replace(", approx.", "")
        axes.set_title(title, fontsize=9, color=INK, loc="left")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BASELINE_COLOR, OPTIMIZED_COLOR)]
    labels = [f"Baseline: {experiment.baseline.label}"]
    labels.append(f"Candidate: {experiment.winner.label if experiment.winner else ''}")
    top = 1 - 0.55 / figure.get_figheight()
    figure.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0.01, top),
        ncols=2,
        frameon=False,
        fontsize=9.5,
    )
    figure.suptitle(
        "Baseline and candidate on the test split",
        x=0.02, y=1 - 0.15 / figure.get_figheight(), ha="left", fontsize=12, color=INK,
    )  # fmt: skip
    figure.tight_layout(rect=(0, 0, 1, 1 - 0.95 / figure.get_figheight()))
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)


def _paired_bars(axes: Axes, rows: Sequence[MetricComparison], maximum: float | None) -> None:
    thickness = 0.36
    largest = maximum or max((max(r.baseline, r.optimized) for r in rows), default=1) or 1
    for position, row in enumerate(rows):
        pairs = ((-0.2, row.baseline, BASELINE_COLOR), (0.2, row.optimized, OPTIMIZED_COLOR))
        for offset, value, color in pairs:
            axes.barh(position + offset, value, height=thickness, color=color)
            axes.text(
                value + largest * 0.01, position + offset, _number(value),
                va="center", fontsize=8.5, color=INK,
            )  # fmt: skip
    labels = [
        f"{_name(r.metric)}{'' if r.higher_is_better else ' (lower is better)'}" for r in rows
    ]
    axes.set_yticks(range(len(rows)), labels)
    axes.invert_yaxis()
    axes.set_xlim(0, largest * (1.08 if maximum else 1.3))
    _style(axes, "x")
    axes.tick_params(axis="y", colors=INK)
