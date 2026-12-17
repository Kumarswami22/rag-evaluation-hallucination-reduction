"""Run an optimisation experiment and write its reports.

Examples:
    python -m scripts.run_experiment                      # config/experiments.yaml as it stands
    python -m scripts.run_experiment --retrieval-only     # no LLM and no LLM key needed
    python -m scripts.run_experiment --per-category 2 --finalists 1
    python -m scripts.run_experiment --sweep-from 20260101-120000-abc123
    python -m scripts.run_experiment --report 20260101-120000-abc123   # rebuild reports only
"""

from __future__ import annotations

import argparse
import sys

from app.core.config import get_settings, load_yaml
from app.core.exceptions import RagError
from app.core.logging import configure_logging
from app.core.services import Services
from app.experiments.report import write_reports
from app.experiments.runner import ExperimentRunner, new_experiment
from app.experiments.store import ExperimentStore
from app.schemas.experiments import ExperimentConfig


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--retrieval-only", action="store_true", help="skip the answer stage")
    parser.add_argument("--per-category", type=int, help="questions per category in stage 2")
    parser.add_argument("--finalists", type=int, help="configurations that reach stage 2")
    parser.add_argument("--ragas-metrics", nargs="*", help="RAGAS metrics to compute")
    parser.add_argument("--relevancy-questions", type=int, help="questions per relevancy score")
    parser.add_argument("--sweep-from", metavar="ID", help="reuse the sweep of an experiment")
    parser.add_argument("--report", metavar="ID", help="rebuild the reports of an experiment")
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(settings.log_level, json_output=False)
    try:
        if args.report:
            store = ExperimentStore(settings.reports_dir)
            write_reports(store.load(args.report), store.directory(args.report))
            print(store.directory(args.report) / "report.md")
            return 0

        config = ExperimentConfig(**load_yaml(settings.experiment_config_path))
        changes = {
            "samples_per_category": args.per_category,
            "finalists": args.finalists,
            "ragas_metrics": args.ragas_metrics,
            "relevancy_questions": args.relevancy_questions,
            "enabled": False if args.retrieval_only else None,
        }
        stage = config.answer_stage.model_dump()
        stage |= {k: v for k, v in changes.items() if v is not None}
        config = ExperimentConfig(**{**config.model_dump(), "answer_stage": stage})

        services = Services(settings)
        runner = ExperimentRunner(services)
        experiment = runner.run(new_experiment(services, config, "cli"), args.sweep_from)
    except RagError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(experiment.recommendation)
    print(runner.store.directory(experiment.experiment_id) / "report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
