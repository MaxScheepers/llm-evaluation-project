"""
Scoring methods for evaluating model answers against reference answers.

Three methods:
  - exact_match:          normalise + substring check → 0 or 5
  - embedding_similarity: cosine similarity via sentence-transformers → 0–5
  - llm_judge:            local Ollama LLM rates correctness/completeness/clarity → avg 1–5
"""

import json
import logging
import os
import re
import asyncio
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from sentence_transformers import SentenceTransformer

from retry import attempts_for, with_retry

log = logging.getLogger("scoring")


class JudgeError(Exception):
    """The LLM judge could not produce a valid score (call failed or output unusable)."""


# ---------------------------------------------------------------------------
# Exact match
# ---------------------------------------------------------------------------

def _normalise(text: str) -> str:
    """Lowercase, join digit groups ("299 792 458"), collapse whitespace, strip punctuation."""
    text = text.lower().strip()
    text = re.sub(r"(?<=\d)[ ,](?=\d{3}(?!\d))", "", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text


def exact_match(reference: str, model_answer: str) -> float:
    """
    Return 5.0 if the reference occurs in the answer as whole words, else 0.0.
    The reference may list alternatives separated by "|" (e.g. "8|eight"); one hit is enough.
    Whole-word matching stops short references like "Au" from hitting inside "because".
    """
    answer = _normalise(model_answer)
    refs = [r for r in (_normalise(a) for a in reference.split("|")) if r]
    if not refs:
        return 5.0  # empty reference matches everything
    for ref in refs:
        if re.search(rf"(?<!\w){re.escape(ref)}(?!\w)", answer):
            return 5.0
    return 0.0


# ---------------------------------------------------------------------------
# Embedding similarity
# ---------------------------------------------------------------------------

# Embedding runs in worker threads (see score()). One call at a time: it keeps CPU use
# predictable and makes the first model load happen only once.
_embed_lock = threading.Lock()


@lru_cache(maxsize=1)
def _get_embedder() -> SentenceTransformer:
    return SentenceTransformer("all-MiniLM-L6-v2")


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def embedding_similarity(reference: str, model_answer: str) -> float:
    """Cosine similarity between sentence embeddings, scaled to 0–5."""
    with _embed_lock:
        embedder = _get_embedder()
        vecs = embedder.encode([reference, model_answer])
    sim = _cosine_similarity(vecs[0], vecs[1])
    # sim is in [-1, 1]; clamp to [0, 1] then scale
    sim_clamped = max(0.0, sim)
    return round(sim_clamped * 5.0, 3)


# ---------------------------------------------------------------------------
# LLM-as-judge (local Ollama)
# ---------------------------------------------------------------------------

# Local Ollama model used as judge. Must NOT be one of the models under test
# (a model family judging itself is biased). Pull with: ollama pull qwen2.5:7b
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "qwen2.5:7b")

# Covers loading the judge model into memory plus generation.
JUDGE_TIMEOUT_S = 300.0

# Prompt lives in prompts/judge_prompt.txt. Path is relative to this file, so it
# resolves the same locally and inside the Docker image (COPY . . in backend/Dockerfile).
_JUDGE_PROMPT_PATH = Path(__file__).parent / "prompts" / "judge_prompt.txt"
_JUDGE_PROMPT = _JUDGE_PROMPT_PATH.read_text(encoding="utf-8")


async def _ollama_judge_call(prompt: str) -> str:
    """Send the judge prompt to Ollama and return the raw response text."""
    base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    payload = {
        "model": JUDGE_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "format": "json",
        "keep_alive": "30m",  # keep the judge loaded between calls
        "options": {"temperature": 0.0},
    }
    async with httpx.AsyncClient(timeout=JUDGE_TIMEOUT_S) as client:
        resp = await client.post(f"{base_url}/api/chat", json=payload)
        resp.raise_for_status()
        return resp.json()["message"]["content"]


async def warm_up_judge() -> None:
    """Load the judge model into memory with a one-token request (it then stays loaded)."""
    base_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    payload = {
        "model": JUDGE_MODEL,
        "messages": [{"role": "user", "content": "ok"}],
        "stream": False,
        "keep_alive": "30m",
        "options": {"num_predict": 1},
    }
    async with httpx.AsyncClient(timeout=JUDGE_TIMEOUT_S) as client:
        resp = await client.post(f"{base_url}/api/chat", json=payload)
        resp.raise_for_status()


async def llm_judge(question: str, reference: str, model_answer: str) -> float:
    """
    Use a local Ollama LLM to score the answer. Returns the average of
    correctness, completeness, and clarity (1–5 scale).
    Raises JudgeError if the call fails or the output is not valid JSON.
    There is deliberately no fallback to another scoring method.
    """
    prompt = _JUDGE_PROMPT.format(
        question=question,
        reference=reference,
        model_answer=model_answer,
    )

    try:
        raw = (await with_retry(lambda: _ollama_judge_call(prompt), attempts=attempts_for("ollama"), label="judge")).strip()

        # Strip markdown code fences if present
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)

        data: dict[str, Any] = json.loads(raw)
        scores = [
            float(data.get("correctness", 3)),
            float(data.get("completeness", 3)),
            float(data.get("clarity", 3)),
        ]
        # Clamp each criterion to the 1–5 scale. The LLM may return out-of-range values.
        scores = [min(5.0, max(1.0, s)) for s in scores]
        return round(sum(scores) / len(scores), 3)
    except Exception as e:
        raise JudgeError(f"{type(e).__name__}: {e}") from e


# ---------------------------------------------------------------------------
# Unified dispatcher
# ---------------------------------------------------------------------------

async def score(
    method: str,
    question: str,
    reference: str,
    model_answer: str,
) -> float:
    """
    Dispatch to the correct scoring method.
    Always returns a float in [0, 5].
    """
    if method == "exact_match":
        return exact_match(reference, model_answer)
    elif method == "embedding_similarity":
        # CPU-bound and synchronous: run it off the event loop so other calls keep going.
        return await asyncio.to_thread(embedding_similarity, reference, model_answer)
    elif method == "llm_judge":
        return await llm_judge(question, reference, model_answer)
    else:
        raise ValueError(f"Unknown scoring method: {method!r}")
