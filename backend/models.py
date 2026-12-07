"""
Model connectors for Ollama (local) and OpenRouter (cloud).
Each connector exposes a uniform async interface: generate(prompt) -> (text, latency_ms).
"""

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

from config import GENERATION_CONFIG, OLLAMA_BASE_URL, OLLAMA_MODELS, OPENROUTER_MODELS
from ollama_client import ollama_post
from openrouter_client import api_key, openrouter_chat, usage_of

log = logging.getLogger("models")


@dataclass
class ModelResponse:
    text: str
    latency_ms: float
    # Why the model stopped, as the provider reports it: "stop", or "length" when the
    # output limit cut the answer off. None if not reported.
    finish_reason: str | None = None
    # As the provider reports them. cost_usd only for cloud calls.
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cost_usd: float | None = None


class EmptyAnswerError(ValueError):
    """
    A call that returned no text. The model failed, not the infrastructure, so the evaluator
    scores it 0 (for every provider alike). It may still have been billed, so its usage
    comes along, with the latency and the finish reason.
    """

    def __init__(self, message: str, usage: dict | None = None, latency_ms: float | None = None,
                 finish_reason: str | None = None):
        super().__init__(message)
        self.usage = usage or {}
        self.latency_ms = latency_ms
        self.finish_reason = finish_reason


class BaseModel(ABC):
    model_id: str
    provider: str
    model_type: str  # 'local' | 'cloud'

    @abstractmethod
    async def generate(self, prompt: str) -> ModelResponse:
        ...

    async def warm_up(self) -> None:
        """Prepare the model before a run (e.g. load it into memory). Default: nothing."""
        return None


# ---------------------------------------------------------------------------
# Ollama (local)
# ---------------------------------------------------------------------------

class OllamaModel(BaseModel):
    provider = "ollama"
    model_type = "local"

    def __init__(self, ollama_model_name: str, base_url: str | None = None):
        self.ollama_model_name = ollama_model_name
        self.base_url = (base_url or OLLAMA_BASE_URL).rstrip("/")
        self.model_id = self.id_for(ollama_model_name)

    @staticmethod
    def id_for(ollama_model_name: str) -> str:
        """Our internal ID of an Ollama model ("llama3.1:8b" -> "ollama-llama3.1-8b")."""
        return f"ollama-{ollama_model_name.replace(':', '-')}"

    async def generate(self, prompt: str) -> ModelResponse:
        payload = {
            "model": self.ollama_model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": GENERATION_CONFIG["temperature"],
                "seed": GENERATION_CONFIG["seed"],
                "num_predict": GENERATION_CONFIG["max_output_tokens"],
            },
        }
        start = time.perf_counter()
        data = await ollama_post("/api/generate", payload, self.base_url)
        latency_ms = (time.perf_counter() - start) * 1000
        text = (data.get("response") or "").strip()
        reason = data.get("done_reason")
        usage = {"prompt_tokens": data.get("prompt_eval_count"), "completion_tokens": data.get("eval_count")}
        if not text:
            raise EmptyAnswerError(f"Ollama returned no text (done_reason={reason})", usage, latency_ms, reason)
        return ModelResponse(text=text, latency_ms=latency_ms, finish_reason=reason, **usage)

    async def warm_up(self) -> None:
        """Load the model into memory with a one-token request, so the first real call
        does not include the load time in its latency."""
        payload = {"model": self.ollama_model_name, "prompt": "ok", "stream": False,
                   "options": {"num_predict": 1}}
        await ollama_post("/api/generate", payload, self.base_url)


# ---------------------------------------------------------------------------
# OpenRouter (cloud)
# ---------------------------------------------------------------------------

class OpenRouterModel(BaseModel):
    provider = "openrouter"
    model_type = "cloud"

    def __init__(self, model_name: str):
        if not api_key():
            raise EnvironmentError("OPENROUTER_API_KEY not set in environment")
        self.openrouter_model_name = model_name
        self.model_id = self.id_for(model_name)

    @staticmethod
    def id_for(model_name: str) -> str:
        """Our internal ID of an OpenRouter model."""
        return f"openrouter-{model_name}"

    async def generate(self, prompt: str) -> ModelResponse:
        payload = {
            "model": self.openrouter_model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": GENERATION_CONFIG["temperature"],
            "seed": GENERATION_CONFIG["seed"],
            "max_tokens": GENERATION_CONFIG["max_output_tokens"],
            # With require_parameters (openrouter_client) only providers that honour it are used.
            "reasoning": {"enabled": GENERATION_CONFIG["reasoning"]},
        }
        start = time.perf_counter()
        data = await openrouter_chat(payload)
        latency_ms = (time.perf_counter() - start) * 1000

        choice = data["choices"][0]
        reason = choice.get("finish_reason")
        content = (choice.get("message") or {}).get("content")
        usage = usage_of(data)
        if not content or not content.strip():
            raise EmptyAnswerError(f"OpenRouter returned no text content (finish_reason={reason})", usage,
                                   latency_ms, reason)
        return ModelResponse(text=content.strip(), latency_ms=latency_ms, finish_reason=reason, **usage)


# ---------------------------------------------------------------------------
# Registry — convenience factory
# ---------------------------------------------------------------------------

def configured_model_ids() -> list[str]:
    """
    IDs of every model in config.py, cloud models included even without an API key: these
    are the current models. Models of earlier configurations stay in the database but are
    no longer shown (see database.sync_models).
    """
    return [OllamaModel.id_for(n) for n in OLLAMA_MODELS] + [OpenRouterModel.id_for(n) for n in OPENROUTER_MODELS]


def build_default_models() -> list[BaseModel]:
    """
    Instantiate all models that have valid credentials/connectivity.
    Skips cloud models when the relevant API key is missing.
    """
    models: list[BaseModel] = []

    # Local models via Ollama
    for ollama_name in OLLAMA_MODELS:
        models.append(OllamaModel(ollama_name))

    # Cloud models (skip if key missing)
    if api_key():
        for name in OPENROUTER_MODELS:
            try:
                models.append(OpenRouterModel(name))
            except Exception as e:
                log.warning("Skipping OpenRouter model %s: %s", name, e)

    return models
