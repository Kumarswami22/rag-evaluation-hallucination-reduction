"""Configuration: secrets and deployment settings from the environment, pipelines from YAML."""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.exceptions import ConfigurationError

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class RetrievalMode(StrEnum):
    VECTOR = "vector"
    BM25 = "bm25"
    HYBRID = "hybrid"


class IndexConfig(BaseModel):
    """Settings that determine index contents. Changing one requires a different index."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_size: int = Field(512, ge=32, le=8192, description="Chunk size in tokens")
    chunk_overlap: int = Field(50, ge=0, description="Overlap in tokens")

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


class PipelineConfig(IndexConfig):
    """Everything that defines one RAG configuration."""

    top_k: int = Field(5, ge=1, le=50)
    mode: RetrievalMode = RetrievalMode.VECTOR
    candidate_k: int = Field(20, ge=1, le=200, description="Candidates per retriever")
    bm25_weight: float = Field(0.5, ge=0)
    vector_weight: float = Field(0.5, ge=0)
    rrf_k: int = Field(60, ge=1, description="RRF smoothing constant")
    rerank: bool = False

    @model_validator(mode="after")
    def _check_retrieval(self) -> Self:
        if self.candidate_k < self.top_k:
            raise ValueError("candidate_k must be at least top_k")
        if self.mode is RetrievalMode.HYBRID and self.bm25_weight + self.vector_weight == 0:
            raise ValueError("hybrid retrieval needs a non-zero bm25_weight or vector_weight")
        return self

    @property
    def index(self) -> IndexConfig:
        return IndexConfig(chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap)

    @property
    def label(self) -> str:
        rerank = "+rerank" if self.rerank else ""
        return f"{self.mode}{rerank} c{self.chunk_size}/{self.chunk_overlap} k{self.top_k}"

    def fingerprint(self) -> str:
        return stable_hash(self.model_dump(mode="json"))


class ModelPricing(BaseModel):
    input_per_million: float = Field(ge=0)
    output_per_million: float = Field(ge=0)


class Settings(BaseSettings):
    """Deployment settings. Every field can be set by an environment variable or ``.env``."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    llm_provider: Literal["gemini", "ollama"] = "gemini"
    llm_model: str = "gemini-2.5-flash"
    judge_provider: Literal["gemini", "ollama"] | None = None
    judge_model: str | None = None
    google_api_key: SecretStr | None = None
    gemini_base_url: str | None = Field(None, description="Override for a proxy or gateway")
    gemini_thinking_budget: int | None = Field(
        0, description="Gemini 2.5 thinking tokens. 0 turns thinking off; empty uses the default."
    )
    ollama_base_url: str = "http://localhost:11434"
    ollama_context_window: int = Field(8192, ge=1024)
    llm_temperature: float = Field(0.0, ge=0, le=2)
    llm_max_output_tokens: int = Field(2048, ge=64)
    llm_timeout_seconds: float = Field(60, gt=0)
    llm_max_retries: int = Field(3, ge=0, le=10)

    embedding_provider: Literal["google", "fastembed"] = "google"
    embedding_model: str = "gemini-embedding-001"
    embedding_batch_size: int = Field(32, ge=1, le=100)
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "rag-evaluation-hallucination-reduction"
    langsmith_endpoint: str = "https://api.smith.langchain.com"

    storage_dir: Path = PROJECT_ROOT / "storage"
    reports_dir: Path = PROJECT_ROOT / "reports"
    dataset_documents_dir: Path = PROJECT_ROOT / "datasets" / "documents"
    dataset_path: Path = PROJECT_ROOT / "datasets" / "evaluation" / "qa_dataset.json"
    pipeline_config_path: Path = PROJECT_ROOT / "config" / "pipelines.yaml"
    experiment_config_path: Path = PROJECT_ROOT / "config" / "experiments.yaml"
    pricing_config_path: Path = PROJECT_ROOT / "config" / "pricing.yaml"

    active_pipeline: str = "baseline"
    max_upload_mb: int = Field(25, ge=1)
    request_timeout_seconds: float = Field(180, gt=0)
    log_level: str = "INFO"
    log_json: bool = True

    @property
    def resolved_judge(self) -> tuple[str, str]:
        """(provider, model) used for evaluation; defaults to the generation model."""
        return self.judge_provider or self.llm_provider, self.judge_model or self.llm_model


def stable_hash(value: Any, length: int = 12) -> str:
    """Short hash of a JSON-serialisable value, stable across processes."""
    encoded = json.dumps(value, sort_keys=True, default=str).encode()
    return hashlib.sha256(encoded).hexdigest()[:length]


def load_yaml(path: Path) -> dict[str, Any]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigurationError(f"Cannot read configuration file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigurationError(f"{path} must contain a YAML mapping")
    return data


def load_pipelines(path: Path) -> dict[str, PipelineConfig]:
    try:
        return {name: PipelineConfig(**(cfg or {})) for name, cfg in load_yaml(path).items()}
    except (ValidationError, TypeError) as exc:
        raise ConfigurationError(f"Invalid pipeline in {path}: {exc}") from exc


def load_pricing(path: Path) -> dict[str, ModelPricing]:
    """Prices per model. Missing models simply have no cost estimate."""
    if not path.exists():
        return {}
    try:
        models = load_yaml(path).get("models") or {}
        return {name: ModelPricing(**price) for name, price in models.items() if price}
    except (ValidationError, TypeError) as exc:
        raise ConfigurationError(f"Invalid pricing in {path}: {exc}") from exc


@lru_cache
def get_settings() -> Settings:
    return Settings()
