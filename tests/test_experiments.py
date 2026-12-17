from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from app.core.config import PROJECT_ROOT, Settings, load_yaml
from app.core.exceptions import ConfigurationError, NotFoundError, ProviderError
from app.core.services import Services
from app.experiments.analysis import compare, guardrail_violations, objective_score
from app.experiments.runner import ExperimentRunner, new_experiment
from app.experiments.store import ExperimentStore
from app.generation.prompts import ABSTENTION
from app.schemas.experiments import ExperimentConfig, Objective
from tests.conftest import DOCS
from tests.fakes import FakeChatModel, FakeEmbedder, FakeReranker
from tests.test_evaluation import assessment, ragas_reply

SAMPLES = [
    ("leave", "How many weeks of parental leave?", "leave.txt", "receives 20 weeks", "20 weeks"),
    ("w310", "What is the warranty of the AQ-310?", "aq310.md", "warranty of 3 years", "3 years"),
    ("w350", "What is the warranty of the AQ-350?", "aq350.txt", "warranty of 4 years", "4 years"),
]


def objective(**weights: float) -> Objective:
    return Objective(weights=weights or {"a": 1})


def test_objective_rescales_when_a_metric_is_missing():
    target = objective(a=0.5, b=0.5)
    assert objective_score({"a": 1.0, "b": 0.0}, target) == 0.5
    assert objective_score({"a": 1.0, "b": None}, target) == 1.0
    assert objective_score({}, target) is None


def test_guardrails_allow_small_drops_only():
    target = Objective(weights={"a": 1}, max_drop={"a": 0.05})
    assert guardrail_violations({"a": 0.95}, {"a": 1.0}, target) == []
    assert len(guardrail_violations({"a": 0.90}, {"a": 1.0}, target)) == 1
    assert guardrail_violations({"a": None}, {"a": 1.0}, target) == []


def test_comparison_is_paired_and_reports_uncertainty():
    before = [{"m": 0.0, "n": None}, {"m": 0.5, "n": 1.0}, {"m": 0.5, "n": 1.0}]
    after = [{"m": 1.0, "n": 1.0}, {"m": 1.0, "n": None}, {"m": 1.0, "n": 0.5}]
    m, n = compare(before, after)
    assert (m.samples, m.baseline, m.optimized) == (3, pytest.approx(1 / 3), 1)
    assert m.change_percent == pytest.approx(200)
    assert m.ci_low > 0
    assert m.conclusive
    assert (n.samples, n.baseline, n.optimized) == (1, 1.0, 0.5)
    assert compare(before, after) == compare(before, after)


def test_comparison_edge_cases():
    [zero] = compare([{"m": 0.0}], [{"m": 0.0}])
    assert zero.change_percent is None
    assert not zero.conclusive
    with pytest.raises(ValueError, match="same samples"):
        compare([{}], [])


def test_shipped_configuration_covers_the_required_grid():
    config = ExperimentConfig(**load_yaml(PROJECT_ROOT / "config" / "experiments.yaml"))
    configs = config.grid.configurations()
    assert len(configs) == len(set(configs)) == 128
    assert {c.chunk_size for c in configs} == {256, 512, 768, 1024}
    assert {c.top_k for c in configs} == {3, 5, 8, 10}
    weights = config.answer_objective.weights
    assert sum(w for m, w in weights.items() if "faithfulness" in m) < 0.5


# --- Full runs on fake models ----------------------------------------------------------------


def answer_from_sources(prompt: str) -> str:
    """Answers correctly if the evidence was retrieved, like a faithful model."""
    question = prompt.rsplit("Question:", 1)[1]
    for _, sample_question, _, _, fact in SAMPLES:
        if sample_question in question and fact in prompt:
            return f"{fact} [1]."
    return ABSTENTION


def judge_reply(prompt: str, schema: type) -> dict:
    if schema.__name__ == "JudgeAssessment":
        return assessment(4)
    if schema.__name__ == "_Verdicts":
        return {"verdicts": []}
    return ragas_reply(prompt, schema)


@pytest.fixture
def lab(tmp_path: Path) -> Services:
    documents = tmp_path / "documents"
    documents.mkdir()
    for name, text in DOCS.items():
        (documents / name).write_text(text, encoding="utf-8")
    samples = [
        {
            "id": f"{sample_id}-{split}",
            "split": split,
            "category": "c",
            "question": question,
            "ground_truth": fact,
            "evidence": [{"document": document, "text": evidence}],
            "key_facts": [[fact]],
        }
        for split in ("dev", "test")
        for sample_id, question, document, evidence, fact in SAMPLES
    ]
    dataset = tmp_path / "qa.json"
    dataset.write_text(json.dumps({"name": "mini", "version": "1", "samples": samples}))
    settings = Settings(
        storage_dir=tmp_path / "storage",
        reports_dir=tmp_path / "reports",
        dataset_documents_dir=documents,
        dataset_path=dataset,
    )
    return Services(
        settings,
        embedder=FakeEmbedder(),
        reranker=FakeReranker(),
        llm=FakeChatModel(answer_from_sources),
        judge_llm=FakeChatModel(structured=judge_reply),
    )


def experiment_config(**stage) -> ExperimentConfig:
    raw = load_yaml(PROJECT_ROOT / "config" / "experiments.yaml")
    raw["grid"] |= {"chunk_sizes": [64, 128], "overlap_ratios": [0.1], "top_k": [1, 3]}
    raw["answer_stage"] |= stage
    return ExperimentConfig(**raw)


def test_full_experiment_selects_on_dev_and_reports_on_test(lab: Services):
    runner = ExperimentRunner(lab)
    experiment = runner.run(new_experiment(lab, experiment_config(), "cli"))
    assert experiment.status == "completed"
    assert len(experiment.sweep) == 17  # 16 grid points plus the baseline
    assert [(r.label, r.split) for r in experiment.answer_runs][0::3] == [
        (experiment.baseline.label, "dev"),
        (experiment.baseline.label, "test"),
    ]
    test_runs = [r for r in experiment.answer_runs if r.split == "test"]
    assert [r.config for r in test_runs] == [experiment.baseline, experiment.winner]
    assert all(s.sample_id.endswith("-test") for r in test_runs for s in r.results)
    assert {c.metric for c in experiment.comparison} >= {
        "ragas.faithfulness",
        "judge.mean_score",
        "answer.key_fact_recall",
        "cost.generation_latency_ms",
    }
    assert experiment.recommended in (experiment.baseline, experiment.winner)

    directory = runner.store.directory(experiment.experiment_id)
    assert {p.name for p in directory.iterdir()} == {
        "experiment.json",
        "report.md",
        "baseline_evaluation.md",
        "optimized_evaluation.md",
        "sweep.csv",
        "comparison.csv",
        "retrieval_sweep.png",
        "comparison.png",
    }
    with (directory / "sweep.csv").open() as file:
        assert len(list(csv.DictReader(file))) == 17
    assert ExperimentStore(lab.settings.reports_dir).load(experiment.experiment_id) == experiment


def test_interrupted_runs_resume_from_cached_results(lab: Services):
    config = experiment_config(finalists=1)
    ExperimentRunner(lab).run(new_experiment(lab, config, "cli"))
    calls = len(lab.llm.prompts)  # type: ignore[attr-defined]
    assert calls == 6  # two pipelines, three test questions, no dev stage for one finalist
    again = ExperimentRunner(lab).run(new_experiment(lab, config, "cli"))
    assert len(lab.llm.prompts) == calls  # type: ignore[attr-defined]
    assert again.status == "completed"


def test_sweep_can_be_reused_only_under_the_same_conditions(lab: Services):
    runner = ExperimentRunner(lab)
    first = runner.run(new_experiment(lab, experiment_config(enabled=False), "cli"))
    reused = new_experiment(lab, experiment_config(finalists=1), "cli")
    runner.run(reused, sweep_from=first.experiment_id)
    assert (reused.sweep, reused.sweep_source) == (first.sweep, first.experiment_id)
    assert len([r for r in reused.answer_runs if r.split == "test"]) == 2

    raw = experiment_config().model_dump()
    raw["grid"]["top_k"] = [2]
    other = new_experiment(lab, ExperimentConfig(**raw), "cli")
    with pytest.raises(ConfigurationError, match="Cannot reuse"):
        runner.run(other, sweep_from=first.experiment_id)


def test_retrieval_only_needs_no_language_model(lab: Services):
    experiment = ExperimentRunner(lab).run(
        new_experiment(lab, experiment_config(enabled=False), "cli")
    )
    assert experiment.answer_runs == []
    assert experiment.environment.answer_model is None
    assert any(c.metric == "retrieval.context_recall" for c in experiment.comparison)
    assert lab.llm.prompts == []  # type: ignore[attr-defined]


def test_baseline_is_kept_when_the_candidate_is_not_better(lab: Services):
    """All configurations are equal here, so there is no reason to switch."""
    lab._injected = (lab._injected[0], FakeChatModel(ABSTENTION), lab._injected[2])
    raw = experiment_config(finalists=1).model_dump()
    raw["answer_objective"] = {"weights": {"answer.key_fact_recall": 1}, "max_drop": {}}
    experiment = ExperimentRunner(lab).run(new_experiment(lab, ExperimentConfig(**raw), "cli"))
    assert experiment.recommended == experiment.baseline
    assert "Keep the baseline" in experiment.recommendation


def test_failures_are_recorded(lab: Services):
    def fail(prompt: str) -> str:
        raise ProviderError("quota exceeded")

    lab._injected = (lab._injected[0], FakeChatModel(fail), lab._injected[2])
    runner = ExperimentRunner(lab)
    experiment = new_experiment(lab, experiment_config(), "cli")
    with pytest.raises(ProviderError):
        runner.run(experiment)
    saved = runner.store.load(experiment.experiment_id)
    assert saved.status == "failed"
    assert "quota exceeded" in saved.error


def test_unknown_baseline_and_unsafe_ids(lab: Services):
    raw = experiment_config().model_dump() | {"baseline": "nope"}
    with pytest.raises(ConfigurationError, match="nope"):
        new_experiment(lab, ExperimentConfig(**raw), "cli")
    with pytest.raises(NotFoundError):
        ExperimentStore(lab.settings.reports_dir).load("../../etc")
