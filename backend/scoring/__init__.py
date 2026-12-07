"""
Scoring methods for evaluating model answers against reference answers.

Every method returns a score on the same 0–5 scale, where 0 means "wrong" and 5 "fully right":
  - final_answer:         the value on the reply's last line "Answer: <value>" must equal the
                          reference → 5; right value in the wrong format → 3; else 0
  - label_match:          the whole normalised answer must be an allowed label → 5; the reply
                          commits to the right label but says more → 3; else 0
  - llm_judge:            a judge LLM answers, in one call, a yes/no question per checklist
                          item of the task ("must" / "must_not"); the code computes the score
                          from these verdicts (see llm_judge.judge_score) → 0–5
  - unit_tests:           run the model's code against the task's asserts (pass@1, like
                          HumanEval) → passed / total × 5

Modules: rules.py (final_answer, label_match), llm_judge.py, unit_tests.py with its child
process harness.py, and base.py (shared types). This module holds the scoring version and
the dispatcher.

Security note on unit_tests: the model's code runs in a separate Python process
(isolated mode -I, empty environment, fresh temp directory as cwd, no stdin, hard timeout,
capped output). That protects against accidents such as infinite loops, crashes, huge
output or stray files in the working directory. It is NOT a sandbox: deliberately
malicious code can still read and write files, open network connections or fake its
result (see harness.py). The tests also share one namespace with the model's code, so
adversarial code can game the asserts (objects whose __eq__ is always True, overriding
builtins such as abs or sorted). Acceptable for a local prototype that only runs answers of
models we chose ourselves; do not use it for untrusted input.
"""

from .base import FORMAT_FAILURES, ScoredAnswer
from .llm_judge import (
    JUDGE_PROMPT_HASH,
    Extraction,
    JudgeError,
    JudgeResult,
    extract_answer,
    judge,
    judge_checks,
    warm_up_judge,
)
from .rules import final_answer, label_match, needs_extraction, score_extracted
from .unit_tests import UnitTestOutcome, run_unit_tests, unit_test_score

# Methods that call the judge: llm_judge always, the rule methods for format failures.
RULE_METHODS = ("final_answer", "label_match")
JUDGE_METHODS = ("llm_judge", *RULE_METHODS)

__all__ = [
    "FORMAT_FAILURES",
    "JUDGE_METHODS",
    "JUDGE_PROMPT_HASH",
    "RULE_METHODS",
    "SCORING_METHODS",
    "SCORING_VERSION",
    "Extraction",
    "JudgeError",
    "JudgeResult",
    "ScoredAnswer",
    "UnitTestOutcome",
    "judge_checks",
    "may_call_judge",
    "score_detailed",
    "warm_up_judge",
]

# Version of the scoring formulas. A run stores it, so scores made with an older formula
# stay recognisable. Bump it whenever a formula below changes.
# v1: judge = plain average of 1–5 criteria, embedding = raw cosine × 5.
# v2: common 0–5 floor, weighted + gated judge, embedding rescaled from EMBED_FLOOR.
# v3: code tasks scored by unit tests.
# v4: summaries scored by the LLM judge instead of embedding similarity.
# v5: judge answers per-task checklists and the code computes the score; factual and
#     reasoning tasks compare only the final answer line; embedding similarity removed.
# v6: no clarity grade in the judge score; final_answer and label_match give 3 points for
#     the right value in the wrong format.
# v7: an empty answer scores 0 for every provider (before: 0 on Ollama, an error row that
#     left the task out on OpenRouter); models no longer in config.py are left out.
# v8: cloud models answer without reasoning (GENERATION_CONFIG["reasoning"]); the scoring
#     formulas are unchanged, but the answers are not comparable with v7 runs.
SCORING_VERSION = 8

SCORING_METHODS = ("final_answer", "label_match", "llm_judge", "unit_tests")


def _rule_result(method: str, reference: str, model_answer: str) -> ScoredAnswer:
    return (final_answer if method == "final_answer" else label_match)(reference, model_answer)


def may_call_judge(method: str, reference: str, model_answer: str) -> bool:
    """True if scoring this answer calls the judge, so the caller can reserve a slot."""
    if method in RULE_METHODS:
        return needs_extraction(_rule_result(method, reference, model_answer))
    return method == "llm_judge"


async def score_detailed(
    method: str,
    question: str,
    reference: str,
    model_answer: str,
    tests: list[str] | None = None,
    rubric: dict[str, list[str]] | None = None,
) -> ScoredAnswer:
    """
    Dispatch to the correct scoring method. The score is always a float in [0, 5].
    For llm_judge the judge's details come along, for a format failure of a rule method
    what the judge read (JudgeError if that fails), for unit_tests the test outcome.
    `tests` (asserts as source lines) is needed by unit_tests only, `rubric` (the
    checklist) by llm_judge only.
    """
    if method in RULE_METHODS:
        result = _rule_result(method, reference, model_answer)
        if not needs_extraction(result):
            return result
        extraction = await extract_answer(question, model_answer)
        result = score_extracted(method, reference, model_answer, extraction.value)
        result.extraction = extraction
        return result
    elif method == "llm_judge":
        if not rubric or not rubric.get("must"):
            raise ValueError("Scoring method 'llm_judge' needs a checklist with 'must' items")
        result = await judge(question, rubric, model_answer)
        return ScoredAnswer(result.score, result)
    elif method == "unit_tests":
        if not tests:
            raise ValueError("Scoring method 'unit_tests' needs a non-empty list of tests")
        outcome = await run_unit_tests(model_answer, tests)
        note = outcome.summary if outcome.passed < outcome.total else None
        return ScoredAnswer(unit_test_score(outcome), tests=outcome, note=note)
    else:
        raise ValueError(f"Unknown scoring method: {method!r}")
