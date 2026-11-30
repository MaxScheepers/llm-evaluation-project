"""
Model connectors for Ollama (local) and Groq.
Each connector exposes a uniform async interface: generate(prompt) -> (text, latency_ms).
"""

import logging
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import httpx
from dotenv import load_dotenv

load_dotenv()

log = logging.getLogger("models")

# Per-request timeout for Ollama. Covers loading the model into memory plus generation.
OLLAMA_TIMEOUT_S = 300.0

# Sampling settings for every model under test, local and cloud alike, so that the
# comparison is fair (Ollama would otherwise sample at its default temperature 0.8).
# A run stores this dict. With temperature 0 the consistency metric checks how
# deterministic a model is rather than how much its answers vary.
GENERATION_CONFIG: dict[str, float | int] = {"temperature": 0.0, "seed": 42}

@dataclass
class ModelResponse:
    text: str
    latency_ms: float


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
        self.base_url = (base_url or os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
        # Use the Ollama model name as our internal ID (spaces → dashes)
        self.model_id = f"ollama-{ollama_model_name.replace(':', '-')}"

    async def generate(self, prompt: str) -> ModelResponse:
        url = f"{self.base_url}/api/generate"
        payload = {
            "model": self.ollama_model_name,
            "prompt": prompt,
            "stream": False,
            "options": dict(GENERATION_CONFIG),
        }
        start = time.perf_counter()
        async with httpx.AsyncClient(timeout=OLLAMA_TIMEOUT_S) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
        latency_ms = (time.perf_counter() - start) * 1000
        return ModelResponse(text=data.get("response", "").strip(), latency_ms=latency_ms)

    async def warm_up(self) -> None:
        """Load the model into memory with a one-token request, so the first real call
        does not include the load time in its latency."""
        payload = {"model": self.ollama_model_name, "prompt": "ok", "stream": False,
                   "options": {"num_predict": 1}}
        async with httpx.AsyncClient(timeout=OLLAMA_TIMEOUT_S) as client:
            resp = await client.post(f"{self.base_url}/api/generate", json=payload)
            resp.raise_for_status()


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
        )
        latency_ms = (time.perf_counter() - start) * 1000

        choice = response.choices[0]
        if choice.message.content is None:
            reason = getattr(choice, "finish_reason", None)
            raise ValueError(f"Groq returned no text content (finish_reason={reason})")
        text = choice.message.content.strip()

        return ModelResponse(text=text, latency_ms=latency_ms)


# ---------------------------------------------------------------------------
# Registry — convenience factory
# ---------------------------------------------------------------------------

def build_default_models() -> list[BaseModel]:
    """
    Instantiate all models that have valid credentials/connectivity.
    Skips cloud models when the relevant API key is missing.
    """
    models: list[BaseModel] = []

    # Local models via Ollama. qwen2.5:7b is the judge (scoring.JUDGE_MODEL) and must
    # stay out of this list: a model must not grade itself.
    for ollama_name in ["llama3.1:8b", "mistral:7b"]:
        models.append(OllamaModel(ollama_name))

    # Cloud models (skip if key missing)
    # Groq test models. Verify IDs against the /models endpoint: Groq retires models.
    if os.environ.get("GROQ_API_KEY"):
        for groq_name in ["qwen/qwen3.8-27b", "allam-2-7b"]:
            try:
                models.append(GroqModel(groq_name))
            except Exception as e:
                log.warning("Skipping Groq model %s: %s", groq_name, e)

    return models
