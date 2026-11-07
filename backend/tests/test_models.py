"""
Tests for build_default_models() in models.py.

Only checks which models get registered. No API calls are made.
"""

import models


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
    import scoring

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    tested = [m.ollama_model_name for m in models.build_default_models() if m.provider == "ollama"]
    assert scoring.JUDGE_MODEL not in tested


def test_groq_sdk_retries_are_disabled(monkeypatch):
    # Retries live in retry.py. SDK retries on top would multiply the attempts.
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    assert models.GroqModel("qwen/qwen3.8-27b")._client.max_retries == 0


def test_ollama_timeout_is_300_seconds():
    assert models.OLLAMA_TIMEOUT_S == 300.0
