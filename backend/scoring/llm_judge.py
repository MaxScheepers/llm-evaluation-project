"""
The llm_judge method: a judge model (local on Ollama or in the cloud on OpenRouter) checks
an answer against the task's checklist, and the code computes the score from its verdicts.
"""

import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config import JUDGE_MODEL, JUDGE_PROVIDER
from ollama_client import ollama_post
from openrouter_client import openrouter_chat
from retry import attempts_for, with_retry


class JudgeError(Exception):
    """The LLM judge could not produce a valid score (call failed or output unusable)."""

    def __init__(self, message: str, raw: str | None = None):
        super().__init__(message)
        self.raw = raw  # the judge's raw output, if the call got that far


@dataclass
class CriterionVerdict:
    """The judge's yes/no answer for one checklist item."""
    kind: str  # "must" | "must_not"
    criterion: str
    applies: bool  # the answer does what the criterion describes
    evidence: str  # the judge's quote or short explanation

    @property
    def passed(self) -> bool:
        return self.applies if self.kind == "must" else not self.applies


@dataclass
class JudgeResult:
    """One judged answer: the checklist verdicts, clarity (1–5) and the computed 0–5 score."""
    score: float
    verdicts: list[CriterionVerdict]
    clarity: float
    reasoning: str | None  # the failed criteria in words; None when all passed
    model: str
    raw: str  # JSON: verdicts with the judge's raw outputs (see judge_checks)


# The prompt lives in backend/prompts/. The path is relative to this file, so it resolves the same
# locally and inside the Docker image (COPY . . in backend/Dockerfile).
_JUDGE_PROMPT = (Path(__file__).parent.parent / "prompts" / "judge_prompt.txt").read_text(encoding="utf-8")
# Fingerprint of the prompt text. A run stores it, so results made with an older prompt
# stay recognisable after the prompt is edited.
JUDGE_PROMPT_HASH = hashlib.sha256(_JUDGE_PROMPT.encode("utf-8")).hexdigest()[:16]
JUDGE_SEED = 42
# Context window of the judge. Question, answer, checklist and verdicts must fit: Ollama
# cuts off a longer prompt without an error.
JUDGE_NUM_CTX = 8192
# Output limit of a cloud judge: verdicts with evidence for a long checklist stay far below it.
JUDGE_MAX_TOKENS = 2048


def _verdict_schema(items: int) -> dict[str, Any]:
    """
    The JSON schema Ollama restricts the output to: one required entry "s1", "s2", ... per
    statement, so that none can be skipped, plus clarity. The order matters: the judge has
    to write down its evidence before it decides.
    """
    verdict = {
        "type": "object",
        "properties": {"evidence": {"type": "string"}, "applies": {"type": "boolean"}},
        "required": ["evidence", "applies"],
    }
    properties: dict[str, Any] = {f"s{number}": verdict for number in range(1, items + 1)}
    properties["clarity"] = {"type": "integer", "minimum": 1, "maximum": 5}
    return {"type": "object", "properties": properties, "required": list(properties)}


async def _ollama_judge_call(prompt: str, schema: dict[str, Any]) -> str:
    """Send one judge prompt to Ollama and return the raw response text."""
    payload = {
        "model": JUDGE_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "format": schema,
        "keep_alive": "30m",  # keep the judge loaded between calls
        "options": {"temperature": 0.0, "seed": JUDGE_SEED, "num_ctx": JUDGE_NUM_CTX},
    }
    return (await ollama_post("/api/chat", payload))["message"]["content"]


def _strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """
    The same schema in the subset that strict structured output accepts across providers:
    every object closed (additionalProperties false) and no numeric bounds. Clarity is
    clamped to 1-5 when parsed, so dropping its bounds loses nothing.
    """
    strict = copy.deepcopy(schema)

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object":
                node["additionalProperties"] = False
            node.pop("minimum", None)
            node.pop("maximum", None)
            for value in node.values():
                walk(value)

    walk(strict)
    return strict


async def _openrouter_judge_call(prompt: str, schema: dict[str, Any]) -> str:
    """Send one judge prompt to OpenRouter and return the raw response text."""
    payload = {
        "model": JUDGE_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "seed": JUDGE_SEED,
        "max_tokens": JUDGE_MAX_TOKENS,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "verdicts", "strict": True, "schema": _strict_schema(schema)},
        },
    }
    data = await openrouter_chat(payload)
    content = data["choices"][0]["message"].get("content")
    if not content:
        raise ValueError(f"OpenRouter judge returned no text (finish_reason={data['choices'][0].get('finish_reason')})")
    return content


async def _judge_call(prompt: str, schema: dict[str, Any]) -> str:
    """One judge call on the configured provider."""
    if JUDGE_PROVIDER == "openrouter":
        return await _openrouter_judge_call(prompt, schema)
    return await _ollama_judge_call(prompt, schema)


async def warm_up_judge() -> None:
    """Load a local judge model into memory with a one-token request (it then stays
    loaded). A cloud judge needs no warm-up."""
    if JUDGE_PROVIDER != "ollama":
        return
    payload = {
        "model": JUDGE_MODEL,
        "messages": [{"role": "user", "content": "ok"}],
        "stream": False,
        "keep_alive": "30m",
        # The same context size as the judge calls, or Ollama would reload the model.
        "options": {"num_predict": 1, "num_ctx": JUDGE_NUM_CTX},
    }
    await ollama_post("/api/chat", payload)


# Content dominates: a clear answer that misses required points must not score well.
CONTENT_WEIGHT = 0.85
CLARITY_WEIGHT = 0.15


def judge_score(verdicts: list[CriterionVerdict], clarity: float) -> float:
    """
    The 0–5 score from the checklist and clarity (1–5):
      - any violated "must_not" item: 0
      - no "must" item fulfilled: 0 (clarity alone earns nothing)
      - else 85 % content (share of fulfilled "must" items × 5) and 15 % clarity
        (1–5 rescaled to 0–5).
    """
    must = [v for v in verdicts if v.kind == "must"]
    if not must:
        raise ValueError("a judged task needs at least one 'must' item")
    fulfilled = sum(v.passed for v in must)
    if fulfilled == 0 or any(v.kind == "must_not" and not v.passed for v in verdicts):
        return 0.0
    content = fulfilled / len(must) * 5.0
    clarity_points = (clarity - 1.0) / 4.0 * 5.0
    return round(CONTENT_WEIGHT * content + CLARITY_WEIGHT * clarity_points, 3)


def _parse_verdicts(raw: str, rubric: dict[str, list[str]]) -> tuple[list[CriterionVerdict], float]:
    """
    (verdicts in checklist order, clarity 1–5) from the judge's JSON. A missing entry or a
    non-boolean verdict is an error: a made-up default would put an invented score into
    the statistics. Clarity outside 1–5 is clamped.
    """
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"judge output is not an object: {raw[:200]!r}")
    verdicts: list[CriterionVerdict] = []
    items = [(kind, criterion) for kind in ("must", "must_not") for criterion in rubric.get(kind, [])]
    for number, (kind, criterion) in enumerate(items, 1):
        entry = data.get(f"s{number}")
        applies = entry.get("applies") if isinstance(entry, dict) else None
        if not isinstance(applies, bool):
            raise ValueError(f"judge output has no boolean 'applies' for s{number}: {raw[:200]!r}")
        verdicts.append(CriterionVerdict(kind, criterion, applies, str(entry.get("evidence") or "").strip()))
    clarity = data.get("clarity")
    if isinstance(clarity, bool) or not isinstance(clarity, (int, float)):
        raise ValueError(f"judge output has no numeric 'clarity': {raw[:200]!r}")
    return verdicts, float(min(5, max(1, clarity)))


def _failed_summary(verdicts: list[CriterionVerdict]) -> str | None:
    failed = [
        f"{'Missing' if v.kind == 'must' else 'Violation'}: {v.criterion}"
        for v in verdicts
        if not v.passed
    ]
    return "\n".join(failed) or None


async def judge(question: str, rubric: dict[str, list[str]], model_answer: str) -> JudgeResult:
    """
    Let the judge model check the answer against the task's checklist and rate its
    clarity, all in one call. `rubric` is {"must": [...], "must_not": [...]}. Raises
    JudgeError if the call fails or its output is unusable; the error keeps the raw output
    when there is one. There is deliberately no fallback to another scoring method.
    """
    criteria = [*rubric.get("must", []), *rubric.get("must_not", [])]
    prompt = _JUDGE_PROMPT.format(
        question=question,
        model_answer=model_answer,
        statements="\n".join(f"s{number}: {criterion}" for number, criterion in enumerate(criteria, 1)),
    )
    schema = _verdict_schema(len(criteria))
    raw: str | None = None
    try:
        raw = (await with_retry(
            lambda: _judge_call(prompt, schema), attempts=attempts_for(JUDGE_PROVIDER), label="judge"
        )).strip()
        verdicts, clarity = _parse_verdicts(raw, rubric)
        return JudgeResult(
            score=judge_score(verdicts, clarity),
            verdicts=verdicts,
            clarity=clarity,
            reasoning=_failed_summary(verdicts),
            model=JUDGE_MODEL,
            raw=json.dumps(
                {
                    "criteria": [
                        {"kind": v.kind, "criterion": v.criterion, "applies": v.applies,
                         "passed": v.passed, "evidence": v.evidence}
                        for v in verdicts
                    ],
                    "output": raw,
                },
                ensure_ascii=False,
            ),
        )
    except Exception as e:
        raise JudgeError(f"{type(e).__name__}: {e}", raw=raw) from e


def judge_checks(raw: str | None) -> list[dict[str, Any]] | None:
    """The checklist verdicts stored in a result's judge_raw, one {kind, criterion, passed,
    evidence} per item. None for results without them (other methods, older judge)."""
    try:
        criteria = json.loads(raw or "")["criteria"]
        return [{key: c[key] for key in ("kind", "criterion", "passed", "evidence")} for c in criteria]
    except (ValueError, KeyError, TypeError):
        return None
