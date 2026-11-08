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
import hashlib
import threading
from dataclasses import dataclass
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

    def __init__(self, message: str, raw: str | None = None):
        super().__init__(message)
        self.raw = raw  # the judge's raw output, if the call got that far


@dataclass
class JudgeResult:
    """One judge verdict: the three criteria, their average, and the judge's reasoning."""
    score: float
    correctness: float
    completeness: float
    clarity: float
    reasoning: str | None
    model: str
    raw: str


@dataclass
class ScoredAnswer:
    """A score plus, for llm_judge only, the judge's details."""
    score: float
    judge: JudgeResult | None = None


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
# Fingerprint of the prompt text. A run stores it, so results made with an older prompt
# stay recognisable after the prompt is edited.
JUDGE_PROMPT_HASH = hashlib.sha256(_JUDGE_PROMPT.encode("utf-8")).hexdigest()[:16]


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


async def judge(question: str, reference: str, model_answer: str) -> JudgeResult:
    """
    Use a local Ollama LLM to score the answer on correctness, completeness and clarity
    (1–5 each). The score is their average.
    Raises JudgeError if the call fails or the output is not valid JSON; the error keeps
    the raw judge output when there is one. There is deliberately no fallback to another
    scoring method.
    """
    prompt = _JUDGE_PROMPT.format(
        question=question,
        reference=reference,
        model_answer=model_answer,
    )

    raw: str | None = None
    try:
        raw = (await with_retry(lambda: _ollama_judge_call(prompt), attempts=attempts_for("ollama"), label="judge")).strip()

        # Strip markdown code fences if present
        cleaned = re.sub(r"^```(?:json)?\s*", "", raw)
        cleaned = re.sub(r"\s*```$", "", cleaned)

        data: dict[str, Any] = json.loads(cleaned)
        # Clamp each criterion to the 1–5 scale. The LLM may return out-of-range values.
        correctness, completeness, clarity = (
            min(5.0, max(1.0, float(data.get(key, 3))))
            for key in ("correctness", "completeness", "clarity")
        )
        reasoning = data.get("reasoning")
        return JudgeResult(
            score=round((correctness + completeness + clarity) / 3, 3),
            correctness=correctness,
            completeness=completeness,
            clarity=clarity,
            reasoning=reasoning.strip() if isinstance(reasoning, str) and reasoning.strip() else None,
            model=JUDGE_MODEL,
            raw=raw,
        )
    except Exception as e:
        raise JudgeError(f"{type(e).__name__}: {e}", raw=raw) from e


async def llm_judge(question: str, reference: str, model_answer: str) -> float:
    """The judge's average score alone (1–5). See judge() for the details."""
    return (await judge(question, reference, model_answer)).score


# ---------------------------------------------------------------------------
# Unified dispatcher
# ---------------------------------------------------------------------------

async def score_detailed(
    method: str,
    question: str,
    reference: str,
    model_answer: str,
) -> ScoredAnswer:
    """
    Dispatch to the correct scoring method. The score is always a float in [0, 5].
    For llm_judge the judge's details come along.
    """
    if method == "exact_match":
        return ScoredAnswer(exact_match(reference, model_answer))
    elif method == "embedding_similarity":
        # CPU-bound and synchronous: run it off the event loop so other calls keep going.
        return ScoredAnswer(await asyncio.to_thread(embedding_similarity, reference, model_answer))
    elif method == "llm_judge":
        result = await judge(question, reference, model_answer)
        return ScoredAnswer(result.score, result)
    else:
        raise ValueError(f"Unknown scoring method: {method!r}")


async def score(method: str, question: str, reference: str, model_answer: str) -> float:
    """Like score_detailed, but only the score."""
    return (await score_detailed(method, question, reference, model_answer)).score
