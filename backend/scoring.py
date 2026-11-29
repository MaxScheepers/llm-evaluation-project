"""
Scoring methods for evaluating model answers against reference answers.

Every method returns a score on the same 0–5 scale, where 0 means "wrong" and 5 "fully right":
  - exact_match:          normalise + whole-word check → 0 or 5
  - label_match:          the whole normalised answer must be an allowed label → 0 or 5
  - embedding_similarity: cosine similarity via sentence-transformers, rescaled → 0–5
  - llm_judge:            local Ollama LLM rates correctness/completeness/clarity (1–5 each);
                          weighted, gated on correctness and rescaled → 0–5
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
from typing import TYPE_CHECKING, Any

import httpx
import numpy as np

from retry import attempts_for, with_retry

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

log = logging.getLogger("scoring")

# Version of the scoring formulas. A run stores it, so scores made with an older formula
# stay recognisable. Bump it whenever a formula below changes.
# v1: judge = plain average of 1–5 criteria, embedding = raw cosine × 5.
# v2: common 0–5 floor, weighted + gated judge, embedding rescaled from EMBED_FLOOR.
SCORING_VERSION = 2

SCORING_METHODS = ("exact_match", "label_match", "embedding_similarity", "llm_judge")


class JudgeError(Exception):
    """The LLM judge could not produce a valid score (call failed or output unusable)."""

    def __init__(self, message: str, raw: str | None = None):
        super().__init__(message)
        self.raw = raw  # the judge's raw output, if the call got that far


@dataclass
class JudgeResult:
    """One judge verdict: the three criteria (1–5), the combined 0–5 score, and the reasoning."""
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


def label_match(reference: str, model_answer: str) -> float:
    """
    Return 5.0 only if the whole normalised answer is one of the allowed labels ("|"-separated).
    For classification: unlike exact_match, an answer that names several labels
    ("not payments but fraud") does not count as a hit.
    """
    def norm(text: str) -> str:
        # "account_access", "Account access" and "account-access." are the same label
        return _normalise(text.replace("_", " ").replace("-", " "))

    allowed = {r for r in (norm(a) for a in reference.split("|")) if r}
    return 5.0 if norm(model_answer) in allowed else 0.0


# ---------------------------------------------------------------------------
# Embedding similarity
# ---------------------------------------------------------------------------

# Embedding runs in worker threads (see score()). One call at a time: it keeps CPU use
# predictable and makes the first model load happen only once.
_embed_lock = threading.Lock()


@lru_cache(maxsize=1)
def _get_embedder() -> "SentenceTransformer":
    # Imported here, not at module level: it pulls in torch, which takes seconds to load.
    # Importing scoring (e.g. for SCORING_VERSION) stays cheap that way.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("all-MiniLM-L6-v2")


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


# Cosine similarity that counts as "no match". MiniLM gives unrelated English sentences
# a cosine of roughly 0.0–0.3, so a raw cosine × 5 would hand an off-topic answer up to
# 1.5 points. Similarities from the floor to 1 are spread over 0–5 instead.
EMBED_FLOOR = 0.3


def embedding_similarity(reference: str, model_answer: str) -> float:
    """Cosine similarity between sentence embeddings, rescaled from [EMBED_FLOOR, 1] to 0–5."""
    with _embed_lock:
        embedder = _get_embedder()
        vecs = embedder.encode([reference, model_answer])
    sim = _cosine_similarity(vecs[0], vecs[1])
    scaled = (sim - EMBED_FLOOR) / (1.0 - EMBED_FLOOR)
    return round(min(1.0, max(0.0, scaled)) * 5.0, 3)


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


# Correctness dominates: a clear, complete answer with wrong facts must not score well.
JUDGE_WEIGHTS = {"correctness": 0.6, "completeness": 0.25, "clarity": 0.15}
# At or below this correctness the answer is wrong or broke a rule (the prompt caps
# correctness at 2 for rule violations). The other criteria can then not lift the score.
JUDGE_CORRECTNESS_GATE = 2.0


def _criterion(data: dict[str, Any], key: str) -> float:
    """One criterion from the judge's JSON, clamped to 1–5. Missing or non-numeric is an error:
    a made-up default would put an invented score into the statistics."""
    value = data.get(key)
    try:
        if isinstance(value, bool):
            raise TypeError("bool")
        number = float(value)  # also accepts numeric strings like "4"
    except (TypeError, ValueError):
        raise ValueError(f"judge output has no numeric {key!r}: {value!r}") from None
    if number != number:  # NaN
        raise ValueError(f"judge output has no numeric {key!r}: {value!r}")
    return min(5.0, max(1.0, number))


def judge_score(correctness: float, completeness: float, clarity: float) -> float:
    """
    Combine the three 1–5 criteria into one 0–5 score.
    Weighted mean (JUDGE_WEIGHTS), capped at correctness when correctness is at or below
    the gate, then rescaled from 1–5 to 0–5 so that "completely wrong" is 0 as in exact_match.
    """
    weighted = (
        JUDGE_WEIGHTS["correctness"] * correctness
        + JUDGE_WEIGHTS["completeness"] * completeness
        + JUDGE_WEIGHTS["clarity"] * clarity
    )
    if correctness <= JUDGE_CORRECTNESS_GATE:
        weighted = min(weighted, correctness)
    return round((weighted - 1.0) / 4.0 * 5.0, 3)


async def judge(question: str, reference: str, model_answer: str) -> JudgeResult:
    """
    Use a local Ollama LLM to score the answer on correctness, completeness and clarity
    (1–5 each). The score combines them on the 0–5 scale (see judge_score).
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
        correctness, completeness, clarity = (_criterion(data, key) for key in JUDGE_WEIGHTS)
        reasoning = data.get("reasoning")
        return JudgeResult(
            score=judge_score(correctness, completeness, clarity),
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
    """The judge's score alone (0–5). See judge() for the details."""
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
    elif method == "label_match":
        return ScoredAnswer(label_match(reference, model_answer))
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
