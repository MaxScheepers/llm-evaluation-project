"""
Types and helpers that several scoring methods share.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:  # only for the annotations: both modules import from this one
    from .llm_judge import Extraction, JudgeResult
    from .unit_tests import UnitTestOutcome

# Max characters of a model's value, a test or an error message in a note.
CLIP_CHARS = 200


# Why a result lost points:
#   missing_line  the reply does not end with an "Answer: <value>" line (final_answer only)
#   extra_text    the answer line (label_match: the reply) says more than the value
#   wrong_value   the format is right, the value is not
#   empty_answer  the model returned no text at all (any method; scored 0 by the evaluator)
# missing_line and extra_text are format failures the judge can still read: they score 3
# with the right value and 0 otherwise. An empty answer misses the format too.
FailureType = Literal["missing_line", "extra_text", "wrong_value", "empty_answer"]
READABLE_FORMAT_FAILURES = ("missing_line", "extra_text")
FORMAT_FAILURES = (*READABLE_FORMAT_FAILURES, "empty_answer")


@dataclass
class ScoredAnswer:
    """A score plus the details of the method: the judge's verdict (llm_judge), what the
    judge read from a badly formatted answer (extraction), the test outcome (unit_tests),
    why points are missing (note) and the kind of failure (final_answer, label_match)."""
    score: float
    judge: JudgeResult | None = None
    tests: UnitTestOutcome | None = None
    note: str | None = None
    failure_type: FailureType | None = None
    extraction: Extraction | None = None

    def details(self) -> dict[str, Any] | None:
        """What a result stores as score_details; None if there is nothing beyond the
        score and the judge's own columns."""
        details = {
            "note": self.note,
            "failure_type": self.failure_type,
            "unit_tests": self.tests.cases if self.tests else None,
        }
        return details if any(value is not None for value in details.values()) else None


def clip(text: str) -> str:
    """One line, cut to CLIP_CHARS."""
    text = " ".join(text.split())
    return text if len(text) <= CLIP_CHARS else text[: CLIP_CHARS - 1] + "…"
