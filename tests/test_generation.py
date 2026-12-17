from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from pydantic import BaseModel

from app.core.config import ModelPricing, RetrievalMode, Settings
from app.core.exceptions import (
    ConfigurationError,
    EmptyIndexError,
    ProviderError,
    ProviderTimeoutError,
    StructuredOutputError,
)
from app.embeddings.factory import create_embedder
from app.generation.llm import create_chat_model, track_usage
from app.generation.pipeline import RagPipeline, cited_markers, is_abstention, strip_citations
from app.generation.prompts import ABSTENTION
from app.tracking.tracer import Tracer
from tests.fakes import FakeChatModel


def test_answer_has_traceable_citations(loaded_kb, retriever, tracer, config):
    llm = FakeChatModel("New parents get 20 weeks [1]. Unknown [9].")
    answer = RagPipeline(loaded_kb, retriever, llm, tracer).answer(
        "How long is parental leave?", config
    )
    assert not answer.abstained
    assert [c.document_name for c in answer.citations] == ["leave.txt"]
    assert answer.citations[0].chunk_id == answer.contexts[0].chunk.chunk_id
    assert answer.invalid_citations == [9]
    assert "[1] leave.txt" in llm.prompts[0]


def test_abstention_is_explicit_and_has_no_citations(loaded_kb, retriever, tracer, config):
    pipeline = RagPipeline(loaded_kb, retriever, FakeChatModel(ABSTENTION + " [1]"), tracer)
    answer = pipeline.answer("Who is the chief executive?", config)
    assert answer.abstained
    assert answer.citations == []


def test_no_match_abstains_without_calling_the_model(loaded_kb, retriever, tracer, config):
    llm = FakeChatModel("should not be used")
    bm25 = config.model_copy(update={"mode": RetrievalMode.BM25})
    answer = RagPipeline(loaded_kb, retriever, llm, tracer).answer("xylophone zebra", bm25)
    assert answer.answer == ABSTENTION
    assert llm.prompts == []


def test_empty_index_is_an_error(kb, retriever, tracer, config):
    with pytest.raises(EmptyIndexError):
        RagPipeline(kb, retriever, FakeChatModel(), tracer).answer("question", config)


def test_citation_helpers():
    assert cited_markers("a [2] b [1, 3][2]") == [2, 1, 3]
    assert strip_citations("It is 3 [1], not 4 [2, 3].") == "It is 3, not 4."
    assert is_abstention("**" + ABSTENTION + "** The sources cover leave only.")
    assert not is_abstention("The battery lasts 18 months. The documents do not say who sold it.")


# --- The real provider clients, talking to a local HTTP server -------------------------------


class Reply(BaseModel):
    value: int


class StubServer:
    """Returns queued (status, body) pairs and records requests."""

    def __init__(self) -> None:
        self.queue: list[tuple[int, dict]] = []
        self.requests: list[dict] = []
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stub.requests.append({"path": self.path, "body": body})
                status, payload = stub.queue.pop(0)
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args: object) -> None: ...

        self._server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def server():
    stub = StubServer()
    yield stub
    stub.close()


def gemini_body(text: str) -> dict:
    return {
        "candidates": [
            {"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": "STOP"}
        ],
        "usageMetadata": {
            "promptTokenCount": 100,
            "candidatesTokenCount": 20,
            "thoughtsTokenCount": 5,
            "totalTokenCount": 125,
        },
    }


def gemini(server: StubServer, **overrides):
    settings = Settings(
        google_api_key="test-key", gemini_base_url=server.url, llm_max_retries=0, **overrides
    )
    pricing = {"gemini-2.5-flash": ModelPricing(input_per_million=1, output_per_million=10)}
    return create_chat_model(settings, Tracer(settings), pricing)


def ollama_body(text: str) -> dict:
    return {
        "model": "m",
        "created_at": "2026-01-01T00:00:00Z",
        "done": True,
        "message": {"role": "assistant", "content": text},
        "prompt_eval_count": 7,
        "eval_count": 3,
    }


def local(server: StubServer):
    settings = Settings(llm_provider="ollama", llm_model="m", ollama_base_url=server.url)
    return create_chat_model(settings, Tracer(settings), {})


def test_gemini_request_usage_and_cost(server):
    server.queue.append((200, gemini_body("Hello [1]")))
    with track_usage() as usage:
        assert gemini(server).complete("question", "be brief") == "Hello [1]"
    request = server.requests[0]
    assert request["path"].endswith("models/gemini-2.5-flash:generateContent")
    assert request["body"]["systemInstruction"]["parts"][0]["text"] == "be brief"
    assert request["body"]["generationConfig"]["thinkingConfig"] == {"thinking_budget": 0}
    assert request["body"]["generationConfig"]["maxOutputTokens"] == 2048
    assert (usage.calls, usage.prompt_tokens, usage.completion_tokens) == (1, 100, 25)
    assert usage.estimated_cost_usd == pytest.approx((100 * 1 + 25 * 10) / 1e6)


def test_gemini_structured_output_retries_once(server):
    server.queue += [
        (200, gemini_body('{"value": "x"}')),
        (200, gemini_body('```json\n{"value": 4}\n```')),
    ]
    assert gemini(server).complete_structured("q", Reply).value == 4
    generation = server.requests[0]["body"]["generationConfig"]
    assert generation["responseMimeType"] == "application/json"
    assert "responseJsonSchema" in generation
    assert "rejected" in json.dumps(server.requests[1]["body"])


def test_structured_output_gives_up_after_the_retry(server):
    server.queue += [(200, ollama_body("nonsense"))] * 2
    with pytest.raises(StructuredOutputError):
        local(server).complete_structured("q", Reply)


@pytest.mark.parametrize(
    ("status", "error", "message"),
    [
        (404, ConfigurationError, "LLM_MODEL"),
        (403, ConfigurationError, "API key"),
        (500, ProviderError, "500"),
    ],
)
def test_gemini_errors_are_translated(server, status, error, message):
    server.queue.append((status, {"error": {"code": status, "message": "nope", "status": "X"}}))
    with pytest.raises(error, match=message):
        gemini(server).complete("q")


def test_empty_response_is_an_error(server):
    server.queue.append((200, ollama_body("  ")))
    with pytest.raises(ProviderError, match="empty"):
        local(server).complete("q")


def test_ollama_usage_schema_and_missing_model(server):
    server.queue += [(200, ollama_body('{"value": 2}')), (404, {"error": "model 'm' not found"})]
    llm = local(server)
    with track_usage() as outer, track_usage() as inner:
        assert llm.complete_structured("q", Reply).value == 2
    assert (outer.prompt_tokens, inner.completion_tokens) == (7, 3)
    assert outer.estimated_cost_usd is None
    assert server.requests[0]["body"]["format"]["properties"]["value"]["type"] == "integer"
    with pytest.raises(ConfigurationError, match="ollama pull m"):
        llm.complete("q")


def test_unreachable_provider_and_timeout(server, monkeypatch):
    settings = Settings(llm_provider="ollama", llm_model="m", ollama_base_url="http://127.0.0.1:9")
    with pytest.raises(ProviderError, match="Cannot connect"):
        create_chat_model(settings, Tracer(settings), {}).complete("q")
    import httpx

    llm = local(server)
    monkeypatch.setattr(
        type(llm._llm), "chat", lambda *a, **k: (_ for _ in ()).throw(httpx.ReadTimeout("slow"))
    )
    with pytest.raises(ProviderTimeoutError):
        llm.complete("q")


def test_missing_credentials_name_the_alternative():
    settings = Settings()
    with pytest.raises(ConfigurationError, match="LLM_PROVIDER=ollama"):
        create_chat_model(settings, Tracer(settings), {})
    with pytest.raises(ConfigurationError, match="EMBEDDING_PROVIDER=fastembed"):
        create_embedder(settings)
    with pytest.raises(ConfigurationError, match="LANGSMITH_API_KEY"):
        Tracer(Settings(langsmith_tracing=True))
