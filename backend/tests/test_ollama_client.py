"""Tests for the shared Ollama HTTP call and the judge requests that use it (no network)."""

import asyncio

import httpx
import pytest

import config
import ollama_client
import scoring
from scoring import llm_judge


def _transport(monkeypatch, handler):
    """Route every AsyncClient request to `handler`; returns the timeouts the clients got."""
    real, timeouts = httpx.AsyncClient, []

    def client(**kwargs):
        timeouts.append(kwargs["timeout"])
        return real(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(ollama_client.httpx, "AsyncClient", client)
    return timeouts


def test_post_uses_base_url_path_and_timeout(monkeypatch):
    seen = []

    def handler(request):
        seen.append(str(request.url))
        return httpx.Response(200, json={"ok": True})

    timeouts = _transport(monkeypatch, handler)
    result = asyncio.run(ollama_client.ollama_post("/api/generate", {}, "http://host:1"))
    assert result == {"ok": True}
    assert seen == ["http://host:1/api/generate"]
    assert timeouts == [config.OLLAMA_TIMEOUT_S]


def test_http_errors_are_raised_so_that_retry_can_see_them(monkeypatch):
    _transport(monkeypatch, lambda request: httpx.Response(503))
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(ollama_client.ollama_post("/api/chat", {}))


def test_judge_and_its_warm_up_call_the_chat_endpoint(monkeypatch):
    seen = []

    def handler(request):
        seen.append(request.url.path)
        return httpx.Response(200, json={"message": {"content": "verdict"}})

    _transport(monkeypatch, handler)
    assert asyncio.run(llm_judge._ollama_judge_call("p", {})) == "verdict"
    asyncio.run(scoring.warm_up_judge())
    assert seen == ["/api/chat", "/api/chat"]
