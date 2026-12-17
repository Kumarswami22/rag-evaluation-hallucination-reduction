from __future__ import annotations

import threading
import time
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.core.config import Settings
from app.core.exceptions import ProviderError
from app.core.services import Services
from app.generation.prompts import ABSTENTION
from app.schemas.experiments import ExperimentRunRequest
from tests.conftest import DOCS
from tests.fakes import FakeChatModel, FakeEmbedder, FakeReranker
from tests.test_experiments import experiment_config, judge_reply, lab  # noqa: F401

REPLY = "Every new parent receives 20 weeks of paid parental leave [1]."


def supported(prompt: str, schema: type) -> dict:
    if schema.__name__ == "_Claims":
        return {"claims": ["Every new parent receives 20 weeks of paid parental leave."]}
    if schema.__name__ == "_Verdicts":
        quote = "Every new parent receives 20 weeks of fully paid parental leave"
        row = {"claim_number": 1, "quote": quote, "source": 1, "reason": "r"}
        return {"verdicts": [{**row, "verdict": "supported"}]}
    return judge_reply(prompt, schema)


def make_client(settings: Settings, reply: object = REPLY) -> TestClient:
    services = Services(
        settings,
        embedder=FakeEmbedder(),
        reranker=FakeReranker(),
        llm=FakeChatModel(reply),  # type: ignore[arg-type]
        judge_llm=FakeChatModel(structured=supported),
    )
    return TestClient(create_app(settings, services), raise_server_exceptions=False)


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with make_client(settings) as test_client:
        yield test_client


def upload(client: TestClient, name: str, data: bytes | str):
    data = data.encode() if isinstance(data, str) else data
    return client.post("/documents/upload", files={"file": (name, data)})


def load(client: TestClient) -> dict[str, str]:
    ids = {n: upload(client, n, t).json()["document"]["document_id"] for n, t in DOCS.items()}
    assert client.post("/documents/ingest").status_code == 200
    return ids


def test_document_lifecycle(client: TestClient):
    first = upload(client, "leave.txt", DOCS["leave.txt"])
    assert first.status_code == 201
    document = first.json()["document"]
    assert document["status"] == "uploaded"
    again = upload(client, "copy.txt", DOCS["leave.txt"])
    assert (again.status_code, again.json()["duplicate"]) == (200, True)

    ingested = client.post("/documents/ingest", json={"document_ids": [document["document_id"]]})
    assert ingested.json()["documents_indexed"] == 1
    assert client.post("/documents/ingest").json()["documents_skipped"] == 1
    listing = client.get("/documents").json()
    assert (listing["total"], listing["documents"][0]["status"]) == (1, "ingested")

    deleted = client.delete(f"/documents/{document['document_id']}")
    assert deleted.json()["chunks_removed"] == 1
    assert client.get("/documents").json()["total"] == 0
    assert client.delete(f"/documents/{document['document_id']}").status_code == 404


def test_query_returns_traceable_citations_and_a_claim_report(client: TestClient):
    ids = load(client)
    body = client.post("/rag/query", json={"question": "How long is parental leave?"}).json()
    assert body["answer"] == REPLY
    assert body["flagged"] is False
    [citation] = body["citations"]
    assert citation["document_id"] == ids["leave.txt"]
    assert "20 weeks" in citation["text"]
    report = body["hallucination"]
    assert (report["status"], report["faithfulness_score"]) == ("grounded", 1)
    assert report["source_references"] == ["leave.txt"]


def test_unsupported_answers_are_flagged(settings: Settings):
    with make_client(settings, "New parents receive 52 weeks of leave [1].") as client:
        load(client)
        body = client.post("/rag/query", json={"question": "How long is parental leave?"}).json()
    assert body["flagged"] is True
    assert body["hallucination"]["status"] == "hallucinated"


def test_unanswerable_questions_are_declined_and_flagged(settings: Settings):
    with make_client(settings, ABSTENTION) as client:
        load(client)
        body = client.post("/rag/query", json={"question": "Who is the chief executive?"}).json()
    assert (body["abstained"], body["flagged"], body["citations"]) == (True, True, [])
    assert body["hallucination"]["status"] == "insufficient_evidence"


def test_query_overrides(client: TestClient):
    load(client)
    request = {
        "question": "AQ-310 warranty?",
        "overrides": {"mode": "bm25", "top_k": 1},
        "check_hallucination": False,
    }
    body = client.post("/rag/query", json=request).json()
    assert len(body["contexts"]) == 1
    assert body["contexts"][0]["vector_rank"] is None
    assert body["hallucination"] is None


def test_evaluate_endpoint(client: TestClient):
    load(client)
    sample = {
        "id": "a",
        "question": "How long is parental leave?",
        "ground_truth": "20 weeks",
        "evidence": [{"document": "leave.txt", "text": "receives 20 weeks"}],
        "key_facts": [["20 weeks"]],
    }
    body = client.post("/rag/evaluate", json={"samples": [sample]}).json()
    assert body["summary"]["answer.key_fact_recall"] == 1
    assert body["summary"]["ragas.faithfulness"] == 0.5
    assert body["results"][0]["judge"]["relevance"]["explanation"]


@pytest.mark.parametrize(
    ("method", "path", "kwargs", "status", "code"),
    [
        ("post", "/documents/upload", {"files": {"file": ("a.exe", b"x")}}, 415, "unsupported_document_type"),  # noqa: E501
        ("post", "/documents/upload", {"files": {"file": ("a.pdf", b"x")}}, 422, "document_error"),
        ("post", "/rag/query", {"json": {"question": "Anything indexed?"}}, 409, "empty_index"),
        ("post", "/documents/ingest", {"json": {"document_ids": ["nope"]}}, 404, "not_found"),
        ("get", "/rag/experiments/nope", {}, 404, "not_found"),
    ],
)  # fmt: skip
def test_errors_have_a_status_code_and_a_request_id(client, method, path, kwargs, status, code):
    response = getattr(client, method)(path, **kwargs)
    assert response.status_code == status
    error = response.json()["error"]
    assert error["code"] == code
    assert error["request_id"] == response.headers["X-Request-ID"]


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"question": "ab"},
        {"question": "valid question", "overrides": {"top_k": 0}},
        {"question": "valid question", "overrides": {"mode": "magic"}},
    ],
)
def test_invalid_queries_are_rejected(client: TestClient, body: dict):
    assert client.post("/rag/query", json=body).status_code == 422


def test_upload_size_limit(settings: Settings):
    limited = settings.model_copy(update={"max_upload_mb": 1})
    with make_client(limited) as client:
        assert upload(client, "big.txt", b"a" * (1024 * 1024 + 1)).status_code == 413


def test_provider_failures_and_timeouts(settings: Settings):
    def fail(prompt: str) -> str:
        raise ProviderError("quota exceeded")

    with make_client(settings, fail) as client:
        load(client)
        response = client.post("/rag/query", json={"question": "How long is leave?"})
        assert (response.status_code, response.json()["error"]["code"]) == (502, "provider_error")

    fast = settings.model_copy(update={"request_timeout_seconds": 0.2})
    with make_client(fast, lambda prompt: time.sleep(1) or REPLY) as client:
        client.app.state.services.knowledge_base.ingest(  # type: ignore[attr-defined]
            client.app.state.services.active_pipeline.index  # type: ignore[attr-defined]
        )
        response = client.post("/rag/query", json={"question": "How long is leave?"})
        assert (response.status_code, response.json()["error"]["code"]) == (504, "provider_timeout")


def test_service_starts_without_keys_and_says_what_is_missing(settings: Settings):
    with TestClient(create_app(settings)) as client:
        health = client.get("/health").json()
        assert health["status"] == "degraded"
        assert health["problems"] == ["GOOGLE_API_KEY is not set"]
        response = client.get("/documents")
        assert response.status_code == 503
        assert "GOOGLE_API_KEY" in response.json()["error"]["message"]


def test_documentation_lists_every_endpoint(client: TestClient):
    paths = client.get("/openapi.json").json()["paths"]
    found = {(m.upper(), p) for p, methods in paths.items() for m in methods}
    assert found == {
        ("POST", "/documents/upload"),
        ("POST", "/documents/ingest"),
        ("GET", "/documents"),
        ("DELETE", "/documents/{document_id}"),
        ("POST", "/rag/query"),
        ("POST", "/rag/evaluate"),
        ("POST", "/rag/experiments/run"),
        ("GET", "/rag/experiments"),
        ("GET", "/rag/experiments/{experiment_id}"),
        ("GET", "/health"),
    }


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/rag/experiments/run", {"config": {"grid": {}}}),
        ("/rag/query", {"question": "How long is leave?", "topk": 2}),
        ("/rag/query", {"question": "How long is leave?", "overrides": {"chunk_size": 256}}),
        ("/rag/evaluate", {"samples": [{"id": "a", "question": "q?", "keyfacts": []}]}),
    ],
)
def test_misspelled_fields_are_rejected(client: TestClient, path: str, body: dict):
    """Ignoring them would run something else, such as the full experiment, without notice."""
    response = client.post(path, json=body)
    assert response.status_code == 422
    assert "extra_forbidden" in response.text


def test_experiment_runs_in_the_background(lab: Services):  # noqa: F811
    config = experiment_config(finalists=1)
    body = ExperimentRunRequest(grid=config.grid, answer_stage=config.answer_stage)
    release = threading.Event()
    answer = lab.llm.complete
    lab.llm.complete = lambda *a: release.wait(30) and answer(*a)  # type: ignore[method-assign]
    with TestClient(create_app(lab.settings, lab)) as client:
        started = client.post("/rag/experiments/run", json=body.model_dump(mode="json"))
        assert (started.status_code, started.json()["status"]) == (202, "running")
        assert client.post("/rag/experiments/run").status_code == 409
        release.set()
        client.app.state.experiments.wait(60)  # type: ignore[attr-defined]
        experiment_id = started.json()["experiment_id"]
        detail = client.get(f"/rag/experiments/{experiment_id}").json()
        assert detail["status"] == "completed"
        assert detail["comparison"]
        listing = client.get("/rag/experiments").json()
        assert [e["experiment_id"] for e in listing["experiments"]] == [experiment_id]


def test_experiments_of_a_dead_process_are_marked_interrupted(lab: Services):  # noqa: F811
    from app.experiments.runner import new_experiment
    from app.experiments.store import ExperimentStore

    store = ExperimentStore(lab.settings.reports_dir)
    stale = new_experiment(lab, experiment_config(), "api")
    store.save(stale)
    with TestClient(create_app(lab.settings, lab)):
        assert store.load(stale.experiment_id).status == "interrupted"
