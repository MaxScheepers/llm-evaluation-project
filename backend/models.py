"""
Model connectors for Ollama (local) and Groq.
Each connector exposes a uniform async interface: generate(prompt) -> (text, latency_ms).
"""

import logging
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

from config import GENERATION_CONFIG, GROQ_MODELS, OLLAMA_BASE_URL, OLLAMA_MODELS
from ollama_client import ollama_post

log = logging.getLogger("models")


@dataclass
class ModelResponse:
    text: str
    latency_ms: float
    # Why the model stopped, as the provider reports it: "stop", or "length" when the
    # output limit cut the answer off. None if not reported.
    finish_reason: str | None = None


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
        # Use the Ollama model name as our internal ID (spaces → dashes)
        self.model_id = f"ollama-{ollama_model_name.replace(':', '-')}"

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
        return ModelResponse(
            text=data.get("response", "").strip(), latency_ms=latency_ms, finish_reason=data.get("done_reason")
        )

    async def warm_up(self) -> None:
        """Load the model into memory with a one-token request, so the first real call
        does not include the load time in its latency."""
        payload = {"model": self.ollama_model_name, "prompt": "ok", "stream": False,
                   "options": {"num_predict": 1}}
        await ollama_post("/api/generate", payload, self.base_url)


# ---------------------------------------------------------------------------
# Groq
# ---------------------------------------------------------------------------

class GroqModel(BaseModel):
    provider = "groq"
    model_type = "cloud"

    def __init__(self, model_name: str = "llama-3.1-8b-instant"):
        from groq import AsyncGroq
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError("GROQ_API_KEY not set in environment")
        # max_retries=0: retries are handled in retry.py, not twice (SDK default is 2).
        self._client = AsyncGroq(api_key=api_key, max_retries=0)
        self.groq_model_name = model_name
        self.model_id = f"groq-{model_name}"

    async def generate(self, prompt: str) -> ModelResponse:
        start = time.perf_counter()
        response = await self._client.chat.completions.create(
            model=self.groq_model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=GENERATION_CONFIG["temperature"],
            seed=GENERATION_CONFIG["seed"],
            # The API's newer name is max_completion_tokens; the pinned SDK only knows this one.
            max_tokens=GENERATION_CONFIG["max_output_tokens"],
        )
        latency_ms = (time.perf_counter() - start) * 1000

        choice = response.choices[0]
        reason = getattr(choice, "finish_reason", None)
        if choice.message.content is None:
            raise ValueError(f"Groq returned no text content (finish_reason={reason})")
        text = choice.message.content.strip()

        return ModelResponse(text=text, latency_ms=latency_ms, finish_reason=reason)


# ---------------------------------------------------------------------------
# Registry — convenience factory
# ---------------------------------------------------------------------------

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
    if os.environ.get("GROQ_API_KEY"):
        for groq_name in GROQ_MODELS:
            try:
                models.append(GroqModel(groq_name))
            except Exception as e:
                log.warning("Skipping Groq model %s: %s", groq_name, e)

    return models
