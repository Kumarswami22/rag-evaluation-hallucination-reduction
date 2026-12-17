"""Chat model access: provider selection, structured output, usage accounting and errors."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Protocol

import httpx
import ollama
from google.genai import types as genai_types
from google.genai.errors import APIError
from llama_index.core.llms import LLM, ChatMessage, MessageRole
from pydantic import BaseModel, ValidationError

from app.core.config import ModelPricing, Settings
from app.core.exceptions import (
    ConfigurationError,
    ProviderError,
    ProviderTimeoutError,
    StructuredOutputError,
)
from app.tracking.tracer import Tracer

logger = logging.getLogger(__name__)


class Usage(BaseModel):
    """Accumulated consumption of one or more model calls."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    estimated_cost_usd: float | None = None

    def add(self, other: Usage) -> None:
        self.calls += other.calls
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.latency_ms += other.latency_ms
        if other.estimated_cost_usd is not None:
            self.estimated_cost_usd = (self.estimated_cost_usd or 0) + other.estimated_cost_usd


_active_usage: ContextVar[tuple[Usage, ...]] = ContextVar("active_usage", default=())


@contextmanager
def track_usage() -> Iterator[Usage]:
    """Collect the usage of every model call inside the block, including nested trackers."""
    usage = Usage()
    token = _active_usage.set((*_active_usage.get(), usage))
    try:
        yield usage
    finally:
        _active_usage.reset(token)


class ChatModel(Protocol):
    """What the rest of the application needs from a language model."""

    @property
    def name(self) -> str: ...

    def complete(self, prompt: str, system: str | None = None) -> str: ...

    def complete_structured[T: BaseModel](
        self, prompt: str, schema: type[T], system: str | None = None
    ) -> T: ...


class LlamaIndexChatModel:
    """A LlamaIndex LLM with structured output, token accounting and tracing."""

    def __init__(
        self,
        llm: LLM,
        provider: str,
        model: str,
        tracer: Tracer,
        pricing: ModelPricing | None = None,
    ) -> None:
        self.name = f"{provider}/{model}"
        self._llm = llm
        self._provider = provider
        self._tracer = tracer
        self._pricing = pricing

    def complete(self, prompt: str, system: str | None = None) -> str:
        return self._chat(prompt, system).strip()

    def complete_structured[T: BaseModel](
        self, prompt: str, schema: type[T], system: str | None = None
    ) -> T:
        """Generate output matching ``schema``, retrying once with the validation error."""
        if self._provider == "gemini":
            options: dict[str, Any] = {
                "generation_config": {
                    "response_mime_type": "application/json",
                    "response_json_schema": schema.model_json_schema(),
                }
            }
        else:
            options = {"format": schema.model_json_schema()}

        text = self._chat(prompt, system, **options)
        try:
            return _parse(text, schema)
        except (ValidationError, ValueError) as first_error:
            logger.warning(
                "structured_output_retry", extra={"model": self.name, "schema": schema.__name__}
            )
            retry = (
                f"{prompt}\n\nYour previous reply was rejected: {str(first_error)[:500]}\n"
                "Reply again with complete, valid JSON that matches the schema."
            )
            try:
                return _parse(self._chat(retry, system, **options), schema)
            except (ValidationError, ValueError) as exc:
                raise StructuredOutputError(
                    f"{self.name} did not return valid {schema.__name__} output"
                ) from exc

    def _chat(self, prompt: str, system: str | None, **options: Any) -> str:
        messages = [ChatMessage(role=MessageRole.USER, content=prompt)]
        if system:
            messages.insert(0, ChatMessage(role=MessageRole.SYSTEM, content=system))
        inputs = {"messages": [{"role": m.role.value, "content": m.content} for m in messages]}
        with self._tracer.span("chat_model", "llm", inputs, {"ls_model_name": self.name}) as span:
            started = time.perf_counter()
            try:
                response = self._llm.chat(messages, **options)
            except Exception as exc:
                raise self._translate(exc) from exc
            latency_ms = (time.perf_counter() - started) * 1000
            text = response.message.content or ""
            usage = self._usage(response.raw, latency_ms)
            span.end(
                {"content": text},
                {
                    "input_tokens": usage.prompt_tokens,
                    "output_tokens": usage.completion_tokens,
                    "total_tokens": usage.prompt_tokens + usage.completion_tokens,
                },
            )
        for tracker in _active_usage.get():
            tracker.add(usage)
        if not text.strip():
            raise ProviderError(
                f"{self.name} returned an empty response (blocked by a safety filter, "
                "or LLM_MAX_OUTPUT_TOKENS is too low)"
            )
        return text

    def _usage(self, raw: Any, latency_ms: float) -> Usage:
        data = raw if isinstance(raw, dict) else {}
        if self._provider == "gemini":
            meta = data.get("usage_metadata") or {}
            prompt = meta.get("prompt_token_count") or 0
            # Thinking tokens are billed as output, so count them as output.
            completion = (meta.get("candidates_token_count") or 0) + (
                meta.get("thoughts_token_count") or 0
            )
        else:
            prompt = data.get("prompt_eval_count") or 0
            completion = data.get("eval_count") or 0
        cost = None
        if self._pricing:
            cost = (
                prompt * self._pricing.input_per_million
                + completion * self._pricing.output_per_million
            ) / 1_000_000
        return Usage(
            calls=1,
            prompt_tokens=prompt,
            completion_tokens=completion,
            latency_ms=latency_ms,
            estimated_cost_usd=cost,
        )

    def _translate(self, exc: Exception) -> Exception:
        """Map provider exceptions to application errors with actionable messages."""
        if isinstance(exc, httpx.TimeoutException):
            return ProviderTimeoutError(f"{self.name} did not respond within LLM_TIMEOUT_SECONDS")
        if isinstance(exc, (httpx.ConnectError, ConnectionError)):
            return ProviderError(f"Cannot connect to {self.name}. Is the service running?")
        if isinstance(exc, APIError):
            if exc.code == 404:
                return ConfigurationError(
                    f"{self.name} is not available to this API key. Google limits some models, "
                    "including Gemini 2.5, to accounts that used them before. Set LLM_MODEL to a "
                    "model your key can use."
                )
            if exc.code in (401, 403) or "API key" in str(exc):
                return ConfigurationError(f"{self.name} rejected the API key")
            if exc.code == 504:
                return ProviderTimeoutError(f"{self.name} timed out")
            return ProviderError(f"{self.name} request failed ({exc.code}): {exc.message}")
        if isinstance(exc, ollama.ResponseError):
            if exc.status_code == 404:
                model = self.name.split("/", 1)[1]
                return ConfigurationError(f"Run 'ollama pull {model}' to install {self.name}")
            return ProviderError(f"{self.name} request failed: {exc.error}")
        return ProviderError(f"{self.name} request failed: {type(exc).__name__}: {exc}")


def _parse[T: BaseModel](text: str, schema: type[T]) -> T:
    """Validate JSON output, tolerating a Markdown code fence around it."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`").removeprefix("json").strip()
    return schema.model_validate(json.loads(cleaned))


def create_chat_model(
    settings: Settings,
    tracer: Tracer,
    pricing: dict[str, ModelPricing],
    *,
    judge: bool = False,
) -> ChatModel:
    """Build the generation model, or the judge model when ``judge`` is true."""
    provider, model = (
        settings.resolved_judge if judge else (settings.llm_provider, settings.llm_model)
    )
    llm: LLM
    if provider == "gemini":
        llm = _gemini(settings, model)
    else:
        from llama_index.llms.ollama import Ollama

        llm = Ollama(
            model=model,
            base_url=settings.ollama_base_url,
            temperature=settings.llm_temperature,
            context_window=settings.ollama_context_window,
            request_timeout=settings.llm_timeout_seconds,
            keep_alive="30m",
            additional_kwargs={"num_predict": settings.llm_max_output_tokens, "seed": 0},
        )
    return LlamaIndexChatModel(llm, provider, model, tracer, pricing.get(model))


def _gemini(settings: Settings, model: str) -> LLM:
    from llama_index.llms.google_genai import GoogleGenAI

    if settings.google_api_key is None:
        raise ConfigurationError(
            "LLM_PROVIDER=gemini needs GOOGLE_API_KEY. "
            "Set it, or use LLM_PROVIDER=ollama with a local LLM_MODEL."
        )
    thinking = None
    if settings.gemini_thinking_budget is not None and model.startswith("gemini-2.5"):
        thinking = genai_types.ThinkingConfig(thinking_budget=settings.gemini_thinking_budget)
    return GoogleGenAI(
        model=model,
        api_key=settings.google_api_key.get_secret_value(),
        # Passing both limits avoids a metadata request on start-up.
        max_tokens=settings.llm_max_output_tokens,
        context_window=1_000_000,
        max_retries=settings.llm_max_retries,
        file_mode="inline",
        http_options=genai_types.HttpOptions(
            timeout=int(settings.llm_timeout_seconds * 1000), base_url=settings.gemini_base_url
        ),
        generation_config=genai_types.GenerateContentConfig(
            temperature=settings.llm_temperature,
            max_output_tokens=settings.llm_max_output_tokens,
            thinking_config=thinking,
        ),
    )
