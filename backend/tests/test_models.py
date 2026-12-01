"""
Tests for build_default_models() in models.py.

Only checks which models get registered. No API calls are made.
"""

import asyncio
import types

import pytest

import config
import models
import ollama_client
from scoring import llm_judge


def test_no_keys_returns_only_ollama_models(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    result = models.build_default_models()
    assert len(result) == 2
    assert all(m.provider == "ollama" for m in result)


def test_empty_groq_key_is_treated_as_missing(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "")
    result = models.build_default_models()
    assert all(m.provider == "ollama" for m in result)
    assert len(result) == 2


def test_groq_key_adds_groq_model(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    result = models.build_default_models()
    ids = [m.model_id for m in result]
    assert len(result) == 4
    assert "groq-qwen/qwen3.8-27b" in ids
    assert "groq-allam-2-7b" in ids


def test_groq_constructor_failure_skips_groq_without_raising(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")

    def boom(*args, **kwargs):
        raise RuntimeError("cannot construct")

    monkeypatch.setattr(models, "GroqModel", boom)
    result = models.build_default_models()
    assert len(result) == 2
    assert all(m.provider == "ollama" for m in result)


def test_judge_model_is_not_a_test_model(monkeypatch):

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    tested = [m.ollama_model_name for m in models.build_default_models() if m.provider == "ollama"]
    assert llm_judge.JUDGE_MODEL not in tested


def test_groq_sdk_retries_are_disabled(monkeypatch):
    # Retries live in retry.py. SDK retries on top would multiply the attempts.
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    assert models.GroqModel("qwen/qwen3.8-27b")._client.max_retries == 0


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


def test_groq_sends_the_shared_generation_config(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    model = models.GroqModel("qwen/qwen3.8-27b")
    sent = {}

    async def create(**kwargs):
        sent.update(kwargs)
        message = types.SimpleNamespace(content=" hi ")
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message, finish_reason="stop")])

    model._client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create))
    )
    response = asyncio.run(model.generate("p"))
    assert (response.text, response.finish_reason) == ("hi", "stop")
    assert sent["temperature"] == models.GENERATION_CONFIG["temperature"]
    assert sent["seed"] == models.GENERATION_CONFIG["seed"]
    assert sent["max_tokens"] == models.GENERATION_CONFIG["max_output_tokens"]


def test_groq_answer_without_content_raises_a_clear_error(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    model = models.GroqModel("qwen/qwen3.8-27b")

    async def create(**kwargs):
        choice = types.SimpleNamespace(message=types.SimpleNamespace(content=None), finish_reason="length")
        return types.SimpleNamespace(choices=[choice])

    model._client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create))
    )
    with pytest.raises(ValueError, match="no text content.*length"):
        asyncio.run(model.generate("p"))

