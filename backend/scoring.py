"""
Scoring methods for evaluating model answers against reference answers.

Three methods:
  - exact_match:          normalise + substring check → 0 or 5
  - embedding_similarity: cosine similarity via sentence-transformers → 0–5
  - llm_judge:            Gemini rates correctness/completeness/clarity → avg 1–5
"""

import json
import logging
import os
import re
import asyncio
from functools import lru_cache
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

log = logging.getLogger("scoring")


# ---------------------------------------------------------------------------
# Exact match
# ---------------------------------------------------------------------------

def _normalise(text: str) -> str:
    """Lowercase, collapse whitespace, strip punctuation for fair comparison."""
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text


def exact_match(reference: str, model_answer: str) -> float:
    """Return 5.0 if reference (normalised) is contained in model_answer, else 0.0."""
    if _normalise(reference) in _normalise(model_answer):
        return 5.0
    return 0.0


# ---------------------------------------------------------------------------
# Embedding similarity
# ---------------------------------------------------------------------------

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
    embedder = _get_embedder()
    vecs = embedder.encode([reference, model_answer])
    sim = _cosine_similarity(vecs[0], vecs[1])
    # sim is in [-1, 1]; clamp to [0, 1] then scale
    sim_clamped = max(0.0, sim)
    return round(sim_clamped * 5.0, 3)


# ---------------------------------------------------------------------------
# LLM-as-judge (Gemini)
# ---------------------------------------------------------------------------

_JUDGE_PROMPT = """\
You are an objective evaluator. Given a question, a reference answer, and a model's answer, \
rate the model's answer on a scale of 1–5 for each criterion:
- Correctness (is it factually right?)
- Completeness (does it cover all aspects?)
- Clarity (is it well-expressed?)

Question: {question}
Reference Answer: {reference}
Model Answer: {model_answer}

Respond ONLY in valid JSON with no additional text:
{{"correctness": <int 1-5>, "completeness": <int 1-5>, "clarity": <int 1-5>, "reasoning": "<string>"}}
"""


async def llm_judge(question: str, reference: str, model_answer: str) -> float:
    """
    Use Gemini to score the answer. Returns the average of correctness,
    completeness, and clarity (1–5 scale).
    Falls back to embedding_similarity if Gemini is unavailable.
    """
    from google import genai

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return embedding_similarity(reference, model_answer)

    client = genai.Client(api_key=api_key)

    prompt = _JUDGE_PROMPT.format(
        question=question,
        reference=reference,
        model_answer=model_answer,
    )

    try:
        loop = asyncio.get_running_loop()
        response = await loop.run_in_executor(
            None,
            lambda: client.models.generate_content(model="gemini-1.5-flash", contents=prompt),
        )
        raw = response.text.strip()

        # Strip markdown code fences if present
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)

        data: dict[str, Any] = json.loads(raw)
        scores = [
            float(data.get("correctness", 3)),
            float(data.get("completeness", 3)),
            float(data.get("clarity", 3)),
        ]
        return round(sum(scores) / len(scores), 3)
    except Exception as e:
        log.warning("llm_judge failed (%s), falling back to embedding similarity.", e)
        return embedding_similarity(reference, model_answer)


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
        return embedding_similarity(reference, model_answer)
    elif method == "llm_judge":
        return await llm_judge(question, reference, model_answer)
    else:
        raise ValueError(f"Unknown scoring method: {method!r}")
