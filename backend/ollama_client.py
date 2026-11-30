"""
The one place that talks HTTP to Ollama, for the tested local models and for the judge.
Payloads and endpoints stay with the callers: they differ on purpose.
"""

from typing import Any

import httpx

from config import OLLAMA_BASE_URL, OLLAMA_TIMEOUT_S


async def ollama_post(path: str, payload: dict[str, Any], base_url: str = OLLAMA_BASE_URL) -> dict[str, Any]:
    """POST `payload` to an Ollama endpoint (e.g. "/api/chat") and return the decoded JSON."""
    async with httpx.AsyncClient(timeout=OLLAMA_TIMEOUT_S) as client:
        resp = await client.post(f"{base_url}{path}", json=payload)
        resp.raise_for_status()
        return resp.json()
