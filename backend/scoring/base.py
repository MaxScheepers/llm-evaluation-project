"""
Types and helpers that several scoring methods share.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:  # only for the annotations: both modules import from this one
    from .llm_judge import JudgeResult
    from .unit_tests import UnitTestOutcome

# Max characters of a model's value, a test or an error message in a note.
CLIP_CHARS = 200


# Why a final_answer result scored 0:
#   missing_line  the reply does not end with an "Answer: <value>" line
#   extra_text    the line starts with an accepted value but says more ("60 km/h"). The
#                 answer may still be wrong ("Canberra or Sydney").
#   wrong_value   anything else
FailureType = Literal["missing_line", "extra_text", "wrong_value"]


@dataclass
class ScoredAnswer:
    """A score plus the details of the method: the judge's verdict (llm_judge), the test
    outcome (unit_tests), why points are missing (note; final_answer and unit_tests) and
    the kind of failure (final_answer)."""
    score: float
    judge: JudgeResult | None = None
    tests: UnitTestOutcome | None = None
    note: str | None = None
    failure_type: FailureType | None = None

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
