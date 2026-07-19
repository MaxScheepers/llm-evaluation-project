"""
Model connectors for Ollama (local), Google Gemini, and Groq.
Each connector exposes a uniform async interface: generate(prompt) -> (text, latency_ms, cost).
"""

import asyncio
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import httpx
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Pricing (USD per 1M tokens) — used for rough cost estimation on cloud models.
# Update these if the providers change their pricing.
# ---------------------------------------------------------------------------
_GROQ_PRICING: dict[str, dict[str, float]] = {
    "llama3-8b-8192":        {"input": 0.05,  "output": 0.08},
    "llama-3.1-8b-instant":  {"input": 0.05,  "output": 0.08},
    "mixtral-8x7b-32768":    {"input": 0.24,  "output": 0.24},
    "gemma2-9b-it":          {"input": 0.20,  "output": 0.20},
}
# Gemini 1.5 Flash free tier → effectively $0 within quota
_GEMINI_INPUT_COST_PER_M  = 0.075
_GEMINI_OUTPUT_COST_PER_M = 0.30


@dataclass
class ModelResponse:
    text: str
    latency_ms: float
    cost_usd: float = 0.0
    model_id: str = ""


class BaseModel(ABC):
    model_id: str
    provider: str
    model_type: str  # 'local' | 'cloud'

    @abstractmethod
    async def generate(self, prompt: str) -> ModelResponse:
        ...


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
        payload = {"model": self.ollama_model_name, "prompt": prompt, "stream": False}
        start = time.perf_counter()
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
        latency_ms = (time.perf_counter() - start) * 1000
        return ModelResponse(
            text=data.get("response", "").strip(),
            latency_ms=latency_ms,
            cost_usd=0.0,
            model_id=self.model_id,
        )


# ---------------------------------------------------------------------------
# Google Gemini
# ---------------------------------------------------------------------------

class GeminiModel(BaseModel):
    provider = "gemini"
    model_type = "cloud"

    def __init__(self, model_name: str = "gemini-1.5-flash"):
        import google.generativeai as genai
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError("GEMINI_API_KEY not set in environment")
        genai.configure(api_key=api_key)
        self._client = genai.GenerativeModel(model_name)
        self.gemini_model_name = model_name
        self.model_id = f"gemini-{model_name}"

    async def generate(self, prompt: str) -> ModelResponse:
        start = time.perf_counter()
        # google-generativeai is synchronous; run in executor for async compat
        loop = asyncio.get_running_loop()
        response = await loop.run_in_executor(None, self._client.generate_content, prompt)
        latency_ms = (time.perf_counter() - start) * 1000

        text = response.text.strip() if response.text else ""

        # Rough cost estimate from usage metadata (may not always be populated)
        cost = 0.0
        try:
            usage = response.usage_metadata
            cost = (
                usage.prompt_token_count * _GEMINI_INPUT_COST_PER_M / 1_000_000
                + usage.candidates_token_count * _GEMINI_OUTPUT_COST_PER_M / 1_000_000
            )
        except Exception:
            pass

        return ModelResponse(text=text, latency_ms=latency_ms, cost_usd=cost, model_id=self.model_id)


# ---------------------------------------------------------------------------
# Groq
# ---------------------------------------------------------------------------

class GroqModel(BaseModel):
    provider = "groq"
    model_type = "cloud"

    def __init__(self, model_name: str = "llama3-8b-8192"):
        from groq import AsyncGroq
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError("GROQ_API_KEY not set in environment")
        self._client = AsyncGroq(api_key=api_key)
        self.groq_model_name = model_name
        self.model_id = f"groq-{model_name}"

    async def generate(self, prompt: str) -> ModelResponse:
        start = time.perf_counter()
        response = await self._client.chat.completions.create(
            model=self.groq_model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        latency_ms = (time.perf_counter() - start) * 1000

        text = response.choices[0].message.content.strip()

        # Estimate cost
        pricing = _GROQ_PRICING.get(self.groq_model_name, {"input": 0.0, "output": 0.0})
        usage = response.usage
        cost = (
            usage.prompt_tokens * pricing["input"] / 1_000_000
            + usage.completion_tokens * pricing["output"] / 1_000_000
        )

        return ModelResponse(text=text, latency_ms=latency_ms, cost_usd=cost, model_id=self.model_id)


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
    for ollama_name in ["llama3.1:8b", "mistral:7b", "qwen2.5:7b"]:
        models.append(OllamaModel(ollama_name))

    # Cloud models (skip if key missing)
    if os.environ.get("GEMINI_API_KEY"):
        try:
            models.append(GeminiModel("gemini-1.5-flash"))
        except Exception as e:
            print(f"[models] Skipping Gemini: {e}")

    if os.environ.get("GROQ_API_KEY"):
        try:
            models.append(GroqModel("llama3-8b-8192"))
        except Exception as e:
            print(f"[models] Skipping Groq: {e}")

    return models
