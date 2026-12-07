"""
The one place that talks HTTP to OpenRouter, for the tested cloud models and for the judge.
OpenRouter has one OpenAI-compatible chat endpoint for many providers, so no SDK is needed.
Payloads stay with the callers: they differ on purpose.
"""

import os
from typing import Any

import httpx

from config import OPENROUTER_BASE_URL, OPENROUTER_TIMEOUT_S


class OpenRouterError(Exception):
    """OpenRouter or the model provider behind it reported an error.

    `status_code` is the HTTP status the error belongs to, so that retry.py can decide
    whether to try again (429 and 5xx) or give up (other 4xx).
    """

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


def api_key() -> str | None:
    """The key from the environment; an empty value counts as missing."""
    return os.environ.get("OPENROUTER_API_KEY") or None


def usage_of(data: dict[str, Any]) -> dict[str, Any]:
    """
    Tokens and cost of a chat completion. OpenRouter reports them with every answer; the
    cost is what the account was charged, in credits (1 credit = 1 USD).
    """
    usage = data.get("usage") or {}
    return {
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "cost_usd": usage.get("cost"),
    }


async def openrouter_chat(payload: dict[str, Any]) -> dict[str, Any]:
    """
    POST a chat completion request and return the decoded JSON.

    Every request asks for `require_parameters`: OpenRouter then only routes to providers
    that honour all parameters of the request (temperature, seed, response_format). Without
    it, a provider that ignores `seed` could be chosen silently.
    """
    key = api_key()
    if not key:
        raise EnvironmentError("OPENROUTER_API_KEY not set in environment")
    body = {**payload, "provider": {"require_parameters": True}}
    async with httpx.AsyncClient(timeout=OPENROUTER_TIMEOUT_S) as client:
        resp = await client.post(
            f"{OPENROUTER_BASE_URL}/chat/completions",
            json=body,
            headers={"Authorization": f"Bearer {key}"},
        )
        resp.raise_for_status()
        data = resp.json()
    # A provider failure after the request was accepted comes back as HTTP 200 with an
    # "error" object instead of "choices".
    error = data.get("error")
    if error:
        status = error.get("code")
        # No numeric code: still a provider failure, so treat it as a transient 502.
        raise OpenRouterError(
            str(error.get("message") or error), status if isinstance(status, int) else 502
        )
    if not data.get("choices"):
        raise OpenRouterError("OpenRouter returned no choices", 502)
    return data
