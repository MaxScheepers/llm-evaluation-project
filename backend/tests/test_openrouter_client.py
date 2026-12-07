"""Tests for openrouter_client.py and the OpenRouter judge. No network: httpx is mocked."""

import asyncio

import httpx
import pytest

import openrouter_client
from retry import is_retryable
from scoring import llm_judge


def _mock(monkeypatch, handler):
    real = httpx.AsyncClient
    monkeypatch.setattr(
        openrouter_client.httpx, "AsyncClient",
        lambda **kw: real(transport=httpx.MockTransport(handler), **kw),
    )


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")


def test_request_has_key_and_requires_parameters(monkeypatch):
    seen = {}

    def handler(request):
        seen["auth"] = request.headers["authorization"]
        seen["path"] = request.url.path
        seen["body"] = request.read()
        return httpx.Response(200, json={"choices": [{"message": {"content": "x"}}]})

    _mock(monkeypatch, handler)
    asyncio.run(openrouter_client.openrouter_chat({"model": "m"}))
    assert seen["auth"] == "Bearer test-key"
    assert seen["path"] == "/api/v1/chat/completions"
    assert b'"require_parameters":true' in seen["body"].replace(b" ", b"")


def test_missing_key_raises(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    with pytest.raises(EnvironmentError):
        asyncio.run(openrouter_client.openrouter_chat({}))


def test_http_429_is_retryable(monkeypatch):
    _mock(monkeypatch, lambda request: httpx.Response(429, json={"error": {"message": "slow down"}}))
    with pytest.raises(httpx.HTTPStatusError) as caught:
        asyncio.run(openrouter_client.openrouter_chat({}))
    assert is_retryable(caught.value)


def test_http_401_is_not_retryable(monkeypatch):
    _mock(monkeypatch, lambda request: httpx.Response(401, json={"error": {"message": "bad key"}}))
    with pytest.raises(httpx.HTTPStatusError) as caught:
        asyncio.run(openrouter_client.openrouter_chat({}))
    assert not is_retryable(caught.value)


def test_error_object_in_a_200_response_keeps_its_status(monkeypatch):
    body = {"error": {"code": 502, "message": "provider down"}}
    _mock(monkeypatch, lambda request: httpx.Response(200, json=body))
    with pytest.raises(openrouter_client.OpenRouterError, match="provider down") as caught:
        asyncio.run(openrouter_client.openrouter_chat({}))
    assert caught.value.status_code == 502
    assert is_retryable(caught.value)


def test_error_object_without_a_numeric_code_is_retryable(monkeypatch):
    body = {"error": {"code": None, "message": "Provider returned error"}}
    _mock(monkeypatch, lambda request: httpx.Response(200, json=body))
    with pytest.raises(openrouter_client.OpenRouterError) as caught:
        asyncio.run(openrouter_client.openrouter_chat({}))
    assert is_retryable(caught.value)


def test_response_without_choices_is_a_retryable_error(monkeypatch):
    _mock(monkeypatch, lambda request: httpx.Response(200, json={"choices": []}))
    with pytest.raises(openrouter_client.OpenRouterError, match="no choices") as caught:
        asyncio.run(openrouter_client.openrouter_chat({}))
    assert is_retryable(caught.value)


def test_strict_schema_closes_objects_and_drops_bounds():
    schema = llm_judge._verdict_schema(2)
    strict = llm_judge._strict_schema(schema)
    assert strict["additionalProperties"] is False
    assert strict["properties"]["s1"]["additionalProperties"] is False
    # the original schema, which Ollama gets, is untouched
    assert "additionalProperties" not in schema


def test_openrouter_judge_call_sends_schema_seed_and_model(monkeypatch):
    sent = {}

    async def chat(payload):
        sent.update(payload)
        return {"choices": [{"message": {"content": "verdict"}, "finish_reason": "stop"}]}

    monkeypatch.setattr(llm_judge, "openrouter_chat", chat)
    schema = llm_judge._verdict_schema(1)
    assert asyncio.run(llm_judge._openrouter_judge_call("p", schema)) == "verdict"
    assert sent["model"] == llm_judge.JUDGE_MODEL
    assert (sent["temperature"], sent["seed"]) == (0.0, llm_judge.JUDGE_SEED)
    assert sent["response_format"]["type"] == "json_schema"
    assert sent["response_format"]["json_schema"]["strict"] is True


def test_openrouter_judge_call_without_text_raises(monkeypatch):
    async def chat(payload):
        return {"choices": [{"message": {"content": ""}, "finish_reason": "length"}]}

    monkeypatch.setattr(llm_judge, "openrouter_chat", chat)
    with pytest.raises(ValueError, match="no text.*length"):
        asyncio.run(llm_judge._openrouter_judge_call("p", {}))


def test_judge_uses_the_configured_provider(monkeypatch):
    used = []

    async def fake_openrouter(prompt, schema):
        used.append("openrouter")
        return '{"s1": {"evidence": "e", "applies": true}}'

    monkeypatch.setattr(llm_judge, "JUDGE_PROVIDER", "openrouter")
    monkeypatch.setattr(llm_judge, "_openrouter_judge_call", fake_openrouter)
    result = asyncio.run(llm_judge.judge("q", {"must": ["a"], "must_not": []}, "answer"))
    assert used == ["openrouter"]
    assert result.score == 5.0


def test_cloud_judge_cost_is_attached_to_the_result(monkeypatch):
    async def chat(payload):
        return {"choices": [{"message": {"content": '{"s1": {"evidence": "e", "applies": true}}'}}],
                "usage": {"prompt_tokens": 9, "completion_tokens": 3, "cost": 0.004}}

    monkeypatch.setattr(llm_judge, "JUDGE_PROVIDER", "openrouter")
    monkeypatch.setattr(llm_judge, "openrouter_chat", chat)
    result = asyncio.run(llm_judge.judge("q", {"must": ["a"], "must_not": []}, "answer"))
    assert result.cost_usd == 0.004


def test_usage_of_reads_tokens_and_cost():
    data = {"usage": {"prompt_tokens": 9, "completion_tokens": 3, "cost": 0.004}}
    assert openrouter_client.usage_of(data) == {"prompt_tokens": 9, "completion_tokens": 3, "cost_usd": 0.004}
    assert openrouter_client.usage_of({}) == {"prompt_tokens": None, "completion_tokens": None, "cost_usd": None}


def test_cloud_judge_needs_no_warm_up(monkeypatch):
    monkeypatch.setattr(llm_judge, "JUDGE_PROVIDER", "openrouter")

    async def boom(*a, **kw):
        raise AssertionError("no Ollama call expected")

    monkeypatch.setattr(llm_judge, "ollama_post", boom)
    asyncio.run(llm_judge.warm_up_judge())
