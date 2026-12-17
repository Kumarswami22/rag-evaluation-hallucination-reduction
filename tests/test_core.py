from __future__ import annotations

import json
import logging

import pytest

from app.core.config import PROJECT_ROOT, Settings, load_pipelines, load_pricing
from app.core.exceptions import ConfigurationError
from app.core.logging import JsonFormatter, TextFormatter
from app.core.services import Services


def test_settings_come_from_the_environment(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("GOOGLE_API_KEY", "secret-value")
    settings = Settings()
    assert settings.llm_provider == "ollama"
    assert "secret-value" not in repr(settings)
    assert settings.resolved_judge == ("ollama", "gemini-2.5-flash")


def test_shipped_configuration_is_valid():
    pipelines = load_pipelines(PROJECT_ROOT / "config" / "pipelines.yaml")
    assert {"baseline", "hybrid", "hybrid_rerank"} <= set(pipelines)
    assert pipelines["baseline"].mode == "vector"
    assert load_pricing(PROJECT_ROOT / "config" / "pricing.yaml") == {}


@pytest.mark.parametrize("content", ["- a list", "a: {top_k: 0}", "a: {typo: 1}", "a: [b"])
def test_broken_pipeline_files_are_reported(tmp_path, content):
    path = tmp_path / "pipelines.yaml"
    path.write_text(content)
    with pytest.raises(ConfigurationError, match=r"pipelines\.yaml"):
        load_pipelines(path)


def test_pricing(tmp_path):
    path = tmp_path / "pricing.yaml"
    path.write_text("models: {m: {input_per_million: 1, output_per_million: 2}}")
    assert load_pricing(path)["m"].output_per_million == 2
    assert load_pricing(tmp_path / "missing.yaml") == {}


def test_unknown_active_pipeline(settings: Settings):
    with pytest.raises(ConfigurationError, match="ACTIVE_PIPELINE"):
        Services(settings.model_copy(update={"active_pipeline": "nope"}))


def test_log_formats_include_extra_fields():
    record = logging.makeLogRecord({"msg": "done", "levelname": "INFO", "name": "app", "count": 3})
    assert json.loads(JsonFormatter().format(record))["count"] == 3
    assert TextFormatter().format(record).endswith("done count=3")
