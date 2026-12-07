"""
Tests for build_default_models() in models.py.

Only checks which models get registered. No API calls are made.
"""

import asyncio

import pytest

import config
import models
import ollama_client
from scoring import llm_judge


def test_no_keys_returns_only_ollama_models(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    result = models.build_default_models()
    assert len(result) == 2
    assert all(m.provider == "ollama" for m in result)


def test_empty_key_is_treated_as_missing(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    result = models.build_default_models()
    assert all(m.provider == "ollama" for m in result)
    assert len(result) == 2


def test_key_adds_the_openrouter_models(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    result = models.build_default_models()
    ids = [m.model_id for m in result]
    assert len(result) == 2 + len(config.OPENROUTER_MODELS)
    assert all(f"openrouter-{name}" in ids for name in config.OPENROUTER_MODELS)


def test_configured_ids_match_the_built_models_and_need_no_key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    built = [m.model_id for m in models.build_default_models()]
    monkeypatch.delenv("OPENROUTER_API_KEY")
    assert models.configured_model_ids() == built


def test_constructor_failure_skips_the_model_without_raising(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")

    def boom(*args, **kwargs):
        raise RuntimeError("cannot construct")

    monkeypatch.setattr(models, "OpenRouterModel", boom)
    result = models.build_default_models()
    assert len(result) == 2
    assert all(m.provider == "ollama" for m in result)


def test_judge_model_is_not_a_test_model(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    tested = [m.ollama_model_name for m in models.build_default_models() if m.provider == "ollama"]
    tested += [m.openrouter_model_name for m in models.build_default_models() if m.provider == "openrouter"]
    assert llm_judge.JUDGE_MODEL not in tested


def test_judge_defaults_to_the_local_model():
    assert config.JUDGE_PROVIDER in ("ollama", "openrouter")
    assert config._DEFAULT_JUDGE_MODELS["ollama"] == "qwen2.5:7b"
    # the default cloud judge must not be one of the default tested cloud models
    assert config._DEFAULT_JUDGE_MODELS["openrouter"] not in config.OPENROUTER_MODELS


def test_ollama_timeout_is_300_seconds():
    assert config.OLLAMA_TIMEOUT_S == 300.0


# ---------------------------------------------------------------------------
# Generation settings: the same for every tested model
# ---------------------------------------------------------------------------

class _FakeResponse:
    def raise_for_status(self):
        pass

    def json(self):
        return {"response": " hi ", "done_reason": "length"}


def test_ollama_sends_the_shared_generation_config(monkeypatch):
    sent = {}

    class FakeClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def post(self, url, json):
            sent.update(json)
            return _FakeResponse()

    monkeypatch.setattr(ollama_client.httpx, "AsyncClient", FakeClient)
    response = asyncio.run(models.OllamaModel("llama3.1:8b").generate("p"))
    assert (response.text, response.finish_reason) == ("hi", "length")
    assert sent["options"] == {"temperature": 0.0, "seed": 42, "num_predict": 1024}


def test_openrouter_sends_the_shared_generation_config(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    model = models.OpenRouterModel("google/gemini-2.5-flash-lite")
    sent = {}

    async def chat(payload):
        sent.update(payload)
        return {"choices": [{"message": {"content": " hi "}, "finish_reason": "stop"}]}

    monkeypatch.setattr(models, "openrouter_chat", chat)
    response = asyncio.run(model.generate("p"))
    assert (response.text, response.finish_reason) == ("hi", "stop")
    assert sent["model"] == "google/gemini-2.5-flash-lite"
    assert sent["temperature"] == models.GENERATION_CONFIG["temperature"]
    assert sent["seed"] == models.GENERATION_CONFIG["seed"]
    assert sent["max_tokens"] == models.GENERATION_CONFIG["max_output_tokens"]
    assert sent["reasoning"] == {"enabled": False}


def test_openrouter_answer_without_content_raises_a_clear_error(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    model = models.OpenRouterModel("openai/gpt-4.1-nano")

    async def chat(payload):
        return {"choices": [{"message": {"content": None}, "finish_reason": "length"}]}

    monkeypatch.setattr(models, "openrouter_chat", chat)
    with pytest.raises(ValueError, match="no text content.*length"):
        asyncio.run(model.generate("p"))


def test_an_empty_ollama_answer_raises_like_an_empty_openrouter_answer(monkeypatch):
    async def post(path, payload, base_url):
        return {"response": "  ", "done_reason": "stop", "prompt_eval_count": 7, "eval_count": 1}

    monkeypatch.setattr(models, "ollama_post", post)
    with pytest.raises(models.EmptyAnswerError, match="no text") as caught:
        asyncio.run(models.OllamaModel("llama3.1:8b").generate("p"))
    assert caught.value.finish_reason == "stop" and caught.value.latency_ms is not None
    assert caught.value.usage == {"prompt_tokens": 7, "completion_tokens": 1}


def test_a_whitespace_only_openrouter_answer_counts_as_empty(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    model = models.OpenRouterModel("openai/gpt-4.1-nano")

    async def chat(payload):
        return {"choices": [{"message": {"content": "\n "}, "finish_reason": "stop"}]}

    monkeypatch.setattr(models, "openrouter_chat", chat)
    with pytest.raises(models.EmptyAnswerError):
        asyncio.run(model.generate("p"))


def test_the_cloud_judge_is_the_default_and_the_local_one_the_fallback():
    assert config.default_judge_provider({"OPENROUTER_API_KEY": "k"}) == "openrouter"
    assert config.default_judge_provider({"OPENROUTER_API_KEY": ""}) == "ollama"
    assert config.default_judge_provider({}) == "ollama"
    assert config.default_judge_provider({"OPENROUTER_API_KEY": "k", "JUDGE_PROVIDER": "ollama"}) == "ollama"
