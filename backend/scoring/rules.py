"""
Scoring by fixed rules, without any model: final_answer (factual and reasoning tasks)
and label_match (classification tasks).
"""

import re
from decimal import Decimal

from .base import ScoredAnswer, clip

# ---------------------------------------------------------------------------
# Label match (classification tasks)
# ---------------------------------------------------------------------------

def _normalise(text: str) -> str:
    """Lowercase, join digit groups ("299 792 458"), collapse whitespace, strip punctuation."""
    text = text.lower().strip()
    text = re.sub(r"(?<=\d)[ ,](?=\d{3}(?!\d))", "", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text


def label_match(reference: str, model_answer: str) -> float:
    """
    Return 5.0 only if the whole normalised answer is one of the allowed labels ("|"-separated).
    An answer that names several labels ("not payments but fraud") does not count as a
    hit: a classifier has to commit to one.
    """
    def norm(text: str) -> str:
        # "account_access", "Account access" and "account-access." are the same label
        return _normalise(text.replace("_", " ").replace("-", " "))

    allowed = {r for r in (norm(a) for a in reference.split("|")) if r}
    return 5.0 if norm(model_answer) in allowed else 0.0


# ---------------------------------------------------------------------------
# Final answer (factual and reasoning tasks)
# ---------------------------------------------------------------------------

# "Answer: 42", also written as "**Answer:** 42" or "Final answer: 42".
_ANSWER_LINE = re.compile(r"^[\s>#*_`-]*(?:final\s+)?answer[\s*_`]*:(.*)$", re.IGNORECASE)
_NUMBER = re.compile(r"[+-]?(?:\d{1,3}(?:[ ,]\d{3})+|\d+)(?:\.\d+)?")


def final_answer_value(model_answer: str) -> str | None:
    """
    The value on the answer line, or None if the reply does not end with one. Only the last
    non-empty line counts (a closing code fence is ignored): the prompt asks for exactly
    that, and a value mentioned earlier ("Sydney, not Canberra") must not count.
    """
    lines = [line.strip() for line in model_answer.splitlines()]
    lines = [line for line in lines if line and not line.startswith("```")]
    if not lines:
        return None
    match = _ANSWER_LINE.match(lines[-1])
    if not match:
        return None
    return match.group(1).strip(" \t*_`") or None


def _normalise_value(text: str) -> str | Decimal:
    """
    A number as Decimal, so that 4 == 4.00 and 299,792,458.0 == 299792458 while sign and
    decimal point stay significant. Any other value as lowercase text without quotes,
    abbreviation dots, a closing period or a leading "the". A currency sign is ignored.
    Units are not: the prompt asks for the value alone.
    """
    text = " ".join(text.lower().replace("\u2212", "-").split()).strip(" \"'*_`")
    text = text.rstrip(".!").strip(" \"'*_`")
    number = re.sub(r"^([+-]?)[$€£] ?", r"\1", text)
    if _NUMBER.fullmatch(number):
        return Decimal(re.sub(r"[ ,]", "", number))
    text = re.sub(r"(?<!\d)\.|\.(?!\d)", "", text)  # "a.m." -> "am", "mt." -> "mt"
    return text.removeprefix("the ")


def _starts_with_value(value: str, expected: str | Decimal) -> bool:
    """True if the answer line starts with the expected value and goes on with other text.
    This only classifies a failure; it never changes a score."""
    text = " ".join(value.lower().replace("\u2212", "-").split()).strip(" \"'*_`")
    if isinstance(expected, Decimal):
        number = re.match(rf"([+-]?)[$€£]? ?({_NUMBER.pattern.removeprefix('[+-]?')})", text)
        if not number or Decimal(number[1] + re.sub(r"[ ,]", "", number[2])) != expected:
            return False
        # A unit or an explanation may follow; "5/8" or "5.2.1" is a different value.
        return bool(re.match(r"[\s(%;,:a-z]|\.(?!\d)", text[number.end():]))
    text = _normalise_value(text)
    return isinstance(text, str) and bool(re.match(rf"{re.escape(expected)}(?!\w)", text))


def final_answer(reference: str, model_answer: str) -> ScoredAnswer:
    """
    5.0 if the final answer equals the reference (alternatives separated by "|"), else 0.0
    with the reason in `note` and its kind in `failure_type`. A reply without the answer
    line scores 0: the method also measures whether a model follows the requested format.
    """
    value = final_answer_value(model_answer)
    if value is None:
        return ScoredAnswer(0.0, note="no 'Answer: <value>' line at the end of the reply",
                            failure_type="missing_line")
    allowed = [_normalise_value(r) for r in reference.split("|") if r.strip()]
    actual = _normalise_value(value)
    if actual in allowed:
        return ScoredAnswer(5.0)
    extra = any(_starts_with_value(value, reference) for reference in allowed)
    return ScoredAnswer(0.0, note=f"final answer {clip(value)!r} does not match the reference",
                        failure_type="extra_text" if extra else "wrong_value")
