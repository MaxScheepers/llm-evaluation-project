"""
Scoring by fixed rules: final_answer (factual and reasoning tasks) and label_match
(classification tasks). A right value in the right format scores 5. The rules decide this
without any model, as well as a clearly formatted wrong value (0). For every other reply the
judge reads which value it commits to (see llm_judge.extract_answer), and score_extracted
compares that value: 3 if it is right although the format is not, else 0.
"""

import re
from decimal import Decimal

from .base import READABLE_FORMAT_FAILURES, ScoredAnswer, clip

FULL_SCORE = 5.0
# The right value in the wrong format.
FORMAT_SCORE = 3.0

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


def _norm_label(text: str) -> str:
    """"account_access", "Account access" and "account-access." are the same label."""
    return _normalise(text.replace("_", " ").replace("-", " "))


def _allowed_labels(reference: str) -> set[str]:
    return {r for r in (_norm_label(a) for a in reference.split("|")) if r}


def label_match(reference: str, model_answer: str) -> ScoredAnswer:
    """
    5.0 only if the whole normalised answer is one of the allowed labels ("|"-separated).
    A single word that is no allowed label is a wrong label (0). A longer reply is a format
    failure with a preliminary 0: whether it commits to the right label needs
    score_extracted, so that "not payments but fraud" is read as a whole.
    """
    if _norm_label(model_answer) in _allowed_labels(reference):
        return ScoredAnswer(FULL_SCORE)
    words = model_answer.split()
    if len(words) == 1:
        return ScoredAnswer(0.0, note=f"label {clip(words[0])!r} does not match the reference",
                            failure_type="wrong_value")
    return ScoredAnswer(0.0, note="the reply is not a single allowed label", failure_type="extra_text")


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


def final_answer(reference: str, model_answer: str) -> ScoredAnswer:
    """
    5.0 if the value on the answer line equals the reference (alternatives separated by "|").
    Else a preliminary 0.0 with the reason in `note` and its kind in `failure_type`; unless
    needs_extraction says no, score_extracted decides the final score.
    """
    value = final_answer_value(model_answer)
    if value is None:
        return ScoredAnswer(0.0, note="no 'Answer: <value>' line at the end of the reply",
                            failure_type="missing_line")
    allowed = [_normalise_value(r) for r in reference.split("|") if r.strip()]
    actual = _normalise_value(value)
    if actual in allowed:
        return ScoredAnswer(FULL_SCORE)
    # A bare number where a number is expected is a clearly formatted wrong value.
    if isinstance(actual, Decimal) and all(isinstance(a, Decimal) for a in allowed):
        failure = "wrong_value"
    else:
        failure = "extra_text"
    return ScoredAnswer(0.0, note=f"final answer {clip(value)!r} does not match the reference",
                        failure_type=failure)


# ---------------------------------------------------------------------------
# Format failures: compare the value the judge read
# ---------------------------------------------------------------------------

def needs_extraction(result: ScoredAnswer) -> bool:
    """True if a rule result can only be finished with the value the judge reads."""
    return result.failure_type in READABLE_FORMAT_FAILURES


def _mentions(text: str, expected: str | Decimal) -> bool:
    """True if `text` literally holds the expected value (as a number, or as whole words)."""
    text = " ".join(text.lower().replace("\u2212", "-").split())
    if isinstance(expected, Decimal):
        return any(Decimal(re.sub(r"[ ,]", "", found)) == expected for found in _NUMBER.findall(text))
    text = re.sub(r"(?<!\d)\.|\.(?!\d)", "", text)
    return bool(re.search(rf"(?<!\w){re.escape(expected)}(?!\w)", text))


def score_extracted(method: str, reference: str, model_answer: str, value: str | None) -> ScoredAnswer:
    """
    The final score of a reply the rules could not finish, from the value the judge read
    (None: the reply commits to no answer). The right value counts only if it is literally
    in the reply (final_answer with an answer line: on that line), so a judge that answers
    the task itself cannot give points.
    """
    if method == "final_answer":
        line = final_answer_value(model_answer)
        allowed = [_normalise_value(r) for r in reference.split("|") if r.strip()]
        read = None if value is None else _normalise_value(value)
        source = model_answer if line is None else line
        right = read in allowed and _mentions(source, read)
        if line is None:
            failure = "missing_line"
        elif not right and read is not None and _normalise_value(line) == read:
            failure = "wrong_value"  # the line holds the value alone, and it is wrong
        else:
            failure = "extra_text"
    elif method == "label_match":
        read = None if value is None else _norm_label(value)
        right = read in _allowed_labels(reference) and _mentions(_norm_label(model_answer), read)
        failure = "wrong_value" if not right and read == _norm_label(model_answer) else "extra_text"
    else:
        raise ValueError(f"No extraction for method {method!r}")

    if right:
        return ScoredAnswer(FORMAT_SCORE, note=f"right value {clip(value)!r}, wrong format", failure_type=failure)
    said = "no committed answer" if value is None else f"answer read: {clip(value)!r}"
    return ScoredAnswer(0.0, note=f"does not match the reference ({said})", failure_type=failure)
