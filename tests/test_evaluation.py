from __future__ import annotations

import json

import pytest

from app.core.config import PROJECT_ROOT
from app.core.exceptions import ConfigurationError, ProviderError, StructuredOutputError
from app.core.text import normalize_for_match
from app.evaluation.dataset import dataset_fingerprint, load_dataset, stratified_subset
from app.evaluation.deterministic import citation_validity, key_fact_recall, retrieval_metrics
from app.evaluation.engine import EvaluationEngine, mean_metrics, sample_metrics
from app.evaluation.judge import LLMJudge
from app.evaluation.ragas_evaluator import RagasEvaluator
from app.generation.pipeline import RagPipeline
from app.generation.prompts import ABSTENTION
from app.hallucination.detector import HallucinationDetector
from app.ingestion.parsers import parse_document
from app.schemas.evaluation import EvalSample
from tests.conftest import make_context
from tests.fakes import FakeChatModel, FakeEmbedder

DATASET = PROJECT_ROOT / "datasets" / "evaluation" / "qa_dataset.json"
DOCUMENTS = PROJECT_ROOT / "datasets" / "documents"


def sample(**changes) -> EvalSample:
    values = {
        "id": "s1",
        "question": "How many weeks of parental leave do parents get?",
        "ground_truth": "20 weeks.",
        "evidence": [{"document": "leave.txt", "text": "Every new parent receives 20 weeks"}],
        "key_facts": [["20 weeks"]],
    }
    return EvalSample(**{**values, **changes})


UNANSWERABLE = {
    "answerability": "unanswerable",
    "ground_truth": None,
    "evidence": [],
    "key_facts": [],
}


# --- Dataset ---------------------------------------------------------------------------------


def test_dataset_covers_every_category_and_matches_the_documents():
    dataset = load_dataset(DATASET)
    assert len(list(DOCUMENTS.iterdir())) == 50
    assert {s.category for s in dataset.samples} == {
        "factual",
        "precise",
        "multi_document",
        "incomplete_evidence",
        "unanswerable",
        "misleading",
    }
    texts: dict[str, str] = {}
    for s in dataset.samples:
        assert (s.answerability == "unanswerable") == (not s.evidence)
        for e in s.evidence:
            if e.document not in texts:
                pages = parse_document(e.document, (DOCUMENTS / e.document).read_bytes()).pages
                texts[e.document] = normalize_for_match(" ".join(p.text for p in pages))
            assert normalize_for_match(e.text) in texts[e.document]
        if s.ground_truth and s.key_facts:
            assert key_fact_recall(s.ground_truth, s.key_facts) == 1, s.id


def test_splits_are_disjoint_and_stratified():
    samples = load_dataset(DATASET).samples
    dev = {s.id for s in samples if s.split == "dev"}
    test = {s.id for s in samples if s.split == "test"}
    assert not dev & test
    assert {i.rsplit("-", 1)[0] for i in dev} == {i.rsplit("-", 1)[0] for i in test}
    subset = stratified_subset([s for s in samples if s.split == "test"], 2)
    assert len(subset) == 12
    assert dataset_fingerprint(subset) != dataset_fingerprint(samples)


def test_invalid_datasets_are_rejected(tmp_path):
    path = tmp_path / "data.json"
    with pytest.raises(ConfigurationError):
        load_dataset(path)
    row = {"id": "a", "question": "q"}
    path.write_text(json.dumps({"name": "n", "version": "1", "samples": [row, row]}))
    with pytest.raises(ConfigurationError, match="unique"):
        load_dataset(path)
    with pytest.raises(ValueError, match="unanswerable"):
        sample(answerability="unanswerable")


# --- Deterministic metrics -------------------------------------------------------------------


def test_retrieval_metrics_by_hand():
    s = sample(
        evidence=[{"document": "a", "text": "alpha fact"}, {"document": "b", "text": "beta fact"}],
        expected_documents=["a", "b"],
    )
    chunks = [
        make_context("noise", 1, "a"),
        make_context("the alpha fact here", 2, "a"),
        make_context("beta fact", 3, "wrong-document"),
        make_context("the beta fact", 4, "b"),
    ]
    m = retrieval_metrics(s, chunks)
    assert m.context_precision == pytest.approx((1 / 2 + 2 / 4) / 2)
    assert (m.context_recall, m.hit_rate, m.mrr, m.document_recall) == (1, 1, 0.5, 1)
    top3 = retrieval_metrics(s, chunks[:3])
    assert (top3.context_recall, top3.document_recall) == (0.5, 0.5)
    nothing = retrieval_metrics(s, [])
    assert (nothing.context_precision, nothing.context_recall, nothing.mrr) == (0, 0, 0)


def test_retrieval_metrics_are_undefined_without_evidence():
    m = retrieval_metrics(sample(**UNANSWERABLE), [make_context("text")])
    assert m.context_recall is None is m.context_precision
    assert m.document_recall is None


def test_document_recall_needs_only_the_expected_documents():
    s = sample(evidence=[], expected_documents=["a", "b"])
    m = retrieval_metrics(s, [make_context("text", 1, "a")])
    assert (m.document_recall, m.context_recall) == (0.5, None)


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("It is 48 euros.", 1),
        ("It is 148 euros.", 0),
        ("It is 48.5 euros.", 0),
        ("It is 48, not more.", 1),
        ("Forty", 0),
    ],
)
def test_key_facts_match_whole_values(answer, expected):
    assert key_fact_recall(answer, [["48"]]) == expected


def test_citation_validity_checks_the_cited_source():
    chunks = [make_context("The warranty is 3 years."), make_context("Lunch is at noon.", 2)]
    assert citation_validity("The warranty is 3 years [1].", chunks) == 1
    assert citation_validity("The warranty is 3 years [2].", chunks) == 0
    assert citation_validity("The warranty is 3 years [7].", chunks) == 0
    assert citation_validity("The warranty is 3 years.", chunks) is None
    assert citation_validity("The warranty is 3 years. [1]", chunks) == 1
    assert citation_validity("Lunch is at noon. [2] The warranty is 3 years. [2]", chunks) == 0.5
    assert (
        citation_validity("The warranty is 3 years [1], while lunch is at noon [2].", chunks) == 1
    )
    assert citation_validity("[1]", chunks) is None


# --- RAGAS: the real metric implementations on a scripted model ------------------------------


def ragas_reply(prompt: str, schema: type) -> dict:
    """Schema-valid replies; the judged values are fixed so expected scores are known."""
    name = schema.__name__
    if name == "StatementGeneratorOutput":
        return {"statements": ["one", "two"]}
    if name == "NLIStatementOutput":
        rows = [("one", 1), ("two", 0)]
        return {"statements": [{"statement": s, "reason": "r", "verdict": v} for s, v in rows]}
    if name == "AnswerRelevanceOutput":
        return {"question": "How many weeks of parental leave do parents get?", "noncommittal": 0}
    if name == "ContextPrecisionOutput":
        return {"reason": "r", "verdict": 1 if "relevant chunk" in prompt else 0}
    if name == "ContextRecallOutput":
        return {"classifications": [{"statement": "s", "reason": "r", "attributed": 1}]}
    if name == "ClassificationWithReason":
        return {"TP": [{"statement": "one", "reason": "r"}], "FP": [], "FN": []}
    if name == "ContextRelevanceOutput":
        return {"rating": 2}
    raise AssertionError(f"unexpected schema {name}")


def test_ragas_metrics_compute_known_scores():
    evaluator = RagasEvaluator(FakeChatModel(structured=ragas_reply), FakeEmbedder())
    scores = evaluator.evaluate(sample(), "20 weeks.", False, ["noise", "relevant chunk"])
    assert scores.errors == {}
    assert scores.faithfulness == 0.5
    assert scores.answer_relevancy == pytest.approx(1)
    assert scores.context_precision == pytest.approx(0.5)
    assert scores.context_recall == 1
    assert scores.answer_correctness == pytest.approx(1)
    assert scores.context_relevancy == 1


def test_ragas_never_sees_citation_markers():
    """Regression: markers became claims of their own and halved the faithfulness score."""
    llm = FakeChatModel(structured=ragas_reply)
    metrics = ["faithfulness", "answer_relevancy", "answer_correctness"]
    RagasEvaluator(llm, FakeEmbedder(), metrics).evaluate(
        sample(), "Parents get UNIQUE weeks [7].", False, ["text"]
    )
    seen = [p for p in llm.prompts if "UNIQUE" in p]
    assert seen
    assert not any("[7]" in p for p in seen)


def test_ragas_skips_undefined_metrics_and_reports_failures():
    evaluator = RagasEvaluator(FakeChatModel(structured=ragas_reply), FakeEmbedder())
    skipped = evaluator.evaluate(sample(**UNANSWERABLE), ABSTENTION, True, ["text"])
    defined = {k for k, v in skipped.model_dump(exclude={"errors"}).items() if v is not None}
    assert defined == {"context_relevancy"}

    broken = FakeChatModel(structured=lambda p, s: StructuredOutputError("bad output"))
    failed = RagasEvaluator(broken, FakeEmbedder(), ["faithfulness", "context_recall"]).evaluate(
        sample(), "20 weeks.", False, ["text"]
    )
    assert failed.faithfulness is None
    assert set(failed.errors) == {"faithfulness", "context_recall"}


def test_ragas_rejects_unknown_metrics():
    with pytest.raises(ConfigurationError, match="vibes"):
        RagasEvaluator(FakeChatModel(), FakeEmbedder(), ["vibes"])


# --- Judge, diagnosis and engine -------------------------------------------------------------


def assessment(score: int = 5, severity: str = "none") -> dict:
    names = "factual_correctness evidence_support relevance completeness citation_correctness"
    criteria = {n: {"score": score, "explanation": "e"} for n in names.split()}
    return {**criteria, "hallucination_severity": severity, "hallucination_explanation": "e"}


def test_judge_sees_the_reference_and_rescales_scores():
    llm = FakeChatModel(structured={"JudgeAssessment": assessment(3)})
    assert LLMJudge(llm).assess(sample(), "answer", [make_context("text")]).mean_score == 0.5
    assert "Reference: 20 weeks." in llm.prompts[0]
    LLMJudge(llm).assess(sample(**UNANSWERABLE), "answer", [])
    assert "Declining is correct" in llm.prompts[1]


def engine(kb, retriever, tracer, reply: str, judge: object = None) -> EvaluationEngine:
    return EvaluationEngine(
        kb,
        retriever,
        RagPipeline(kb, retriever, FakeChatModel(reply), tracer),
        HallucinationDetector(None, tracer),
        tracer,
        judge=LLMJudge(FakeChatModel(structured={"JudgeAssessment": judge})) if judge else None,
    )


@pytest.mark.parametrize(
    ("reply", "changes", "cause"),
    [
        ("Every new parent receives 20 weeks of leave [1].", {}, "ok"),
        (ABSTENTION, {}, "false_abstention"),
        ("Every new parent receives 30 weeks of leave [1].", {}, "hallucination"),
        ("Every new parent receives parental leave [1].", {}, "wrong_answer"),
        ("Every new parent receives 20 weeks of leave [2].", {}, "citation_error"),
        (ABSTENTION, UNANSWERABLE, "ok"),
        ("The chief executive is Bob.", UNANSWERABLE, "missed_abstention"),
        (ABSTENTION, {"evidence": [{"document": "x", "text": "not there"}]}, "retrieval_miss"),
    ],
)
def test_diagnosis(loaded_kb, retriever, tracer, config, reply, changes, cause):
    result = engine(loaded_kb, retriever, tracer, reply).evaluate(sample(**changes), config)
    assert result.diagnosis.cause == cause


def test_diagnosis_separates_ranking_from_missing_evidence(loaded_kb, retriever, tracer, config):
    s = sample(
        question="parental leave",
        evidence=[{"document": "aq310.md", "text": "carries a warranty of 3 years"}],
    )
    top1 = config.model_copy(update={"top_k": 1})
    result = engine(loaded_kb, retriever, tracer, ABSTENTION).evaluate(s, top1)
    assert result.diagnosis.cause == "poor_ranking"


def test_engine_keeps_score_families_apart(loaded_kb, retriever, tracer, config):
    reply = "Every new parent receives 20 weeks of leave [1]."
    good = engine(loaded_kb, retriever, tracer, reply, assessment()).evaluate(sample(), config)
    metrics = sample_metrics(good)
    assert metrics["answer.key_fact_recall"] == 1
    assert metrics["judge.mean_score"] == 1
    assert metrics["hallucination.rate"] == 0
    assert not any(name.startswith("ragas.") for name in metrics)


def test_judge_failure_is_recorded_not_hidden(loaded_kb, retriever, tracer, config):
    result = engine(loaded_kb, retriever, tracer, "20 weeks", ProviderError("down")).evaluate(
        sample(), config
    )
    assert result.judge is None
    assert result.judge_error == "down"


def test_mean_metrics_ignores_undefined_values():
    means = mean_metrics([{"a": 1.0, "b": None}, {"a": 0.0, "b": None}, {"a": None}])
    assert means == {"a": 0.5, "b": None}
