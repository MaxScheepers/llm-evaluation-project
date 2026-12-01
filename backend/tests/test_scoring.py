"""
Tests for the scoring package: rules, judge and dispatcher.

No network calls: the Ollama judge call is replaced by a fake that returns canned responses.
"""

import asyncio
import hashlib
import json

import pytest

import scoring
from scoring import llm_judge

RUBRIC = {"must": ["MUST_A", "MUST_B"], "must_not": ["NOT_C"]}


def _reply(applies=None, clarity=5):
    """The judge's JSON for RUBRIC; by default every "must" applies and no "must_not" does."""
    verdicts = {"MUST_A": True, "MUST_B": True, "NOT_C": False, **(applies or {})}
    entries = {f"s{n}": {"evidence": f"about {name}", "applies": value}
               for n, (name, value) in enumerate(verdicts.items(), 1)}
    return json.dumps({**entries, "clarity": clarity})


def _patch_judge(monkeypatch, applies=None, clarity=5, content=None, error=None):
    """
    Patch llm_judge._ollama_judge_call; `content` replaces the reply built by _reply.
    Returns the list that records (prompt, schema).
    """
    calls: list[tuple[str, dict]] = []

    async def fake(prompt, schema):
        calls.append((prompt, schema))
        if error is not None:
            raise error
        return content if content is not None else _reply(applies, clarity)

    monkeypatch.setattr(llm_judge, "_ollama_judge_call", fake)
    return calls


async def _score(*args, **kwargs) -> float:
    return (await scoring.score_detailed(*args, **kwargs)).score


def _judge(question="q", answer="a", rubric=RUBRIC):
    return asyncio.run(llm_judge.judge(question, rubric, answer))


# ---------------------------------------------------------------------------
# final_answer
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("reference, reply", [
    ("Canberra", "The capital is Canberra.\nAnswer: Canberra"),
    ("Canberra", "Answer: canberra."),
    ("8|eight", "**Answer:** 8"),
    ("8|eight", "**Answer: eight**\n\n"),
    ("299792458", "Answer: 299,792,458"),
    ("299792458", "Answer: 299 792 458.0"),
    ("4|4.00", "Answer: $4.00"),
    ("Pacific", "Final answer: the Pacific"),
    ("Mt Everest", "Answer: Mt. Everest"),
    ("11 AM", "Answer: 11 a.m."),
    ("5/8", "Answer: 5/8"),
    ("5", "```\nAnswer: 5\n```"),
])
def test_final_answer_accepts(reference, reply):
    result = scoring.final_answer(reference, reply)
    assert result.score == 5.0 and result.note is None and result.failure_type is None


@pytest.mark.parametrize("reference, reply", [
    ("5", "Answer: -5"),
    ("-5", "Answer: 5"),
    ("314", "Answer: 3.14"),
    ("35", "Answer: 3.5"),
    ("Canberra", "Answer: Sydney, not Canberra"),
    ("60", "Answer: 60 km/h"),
    ("1945", "Answer: 19450"),
])
def test_final_answer_rejects_a_different_value(reference, reply):
    result = scoring.final_answer(reference, reply)
    assert result.score == 0.0 and "does not match" in result.note


@pytest.mark.parametrize("reply", [
    "Canberra",                                        # no answer line
    "Answer: Canberra\nOn second thought, Sydney.",    # not the last line
    "Answer:",                                         # no value
    "",
])
def test_final_answer_needs_the_answer_line_at_the_end(reply):
    result = scoring.final_answer("Canberra", reply)
    assert result.score == 0.0 and "no 'Answer: <value>' line" in result.note


@pytest.mark.parametrize("reference, reply, failure_type", [
    ("Canberra", "It is Canberra.", "missing_line"),
    ("60", "Answer: 60 km/h", "extra_text"),
    ("60", "Answer: 60km", "extra_text"),
    ("4", "Answer: $4 change", "extra_text"),
    ("Canberra", "Answer: Canberra (ACT)", "extra_text"),
    ("8|eight", "Answer: eight planets", "extra_text"),
    ("60", "Answer: 65 km/h", "wrong_value"),
    ("1945", "Answer: 19450", "wrong_value"),
    ("5", "Answer: 5/8", "wrong_value"),
    ("5", "Answer: 5.5 hours", "wrong_value"),
    ("5", "Answer: -5 degrees", "wrong_value"),
    ("Canberra", "Answer: Sydney, not Canberra", "wrong_value"),
    ("Au", "Answer: Aurum", "wrong_value"),
])
def test_final_answer_names_the_kind_of_failure(reference, reply, failure_type):
    result = scoring.final_answer(reference, reply)
    assert result.score == 0.0 and result.failure_type == failure_type


# ---------------------------------------------------------------------------
# judge_score
# ---------------------------------------------------------------------------

def _verdicts(must=(), must_not=()):
    """Verdicts from pass flags: True means the item is passed."""
    return [llm_judge.CriterionVerdict("must", "m", ok, "") for ok in must] + [
        llm_judge.CriterionVerdict("must_not", "n", not ok, "") for ok in must_not
    ]


def test_score_is_85_percent_content_and_15_percent_clarity():
    # 2 of 4 -> content 2.5; clarity 3 -> 2.5 points
    assert llm_judge.judge_score(_verdicts(must=[True, True, False, False]), 3) == 2.5
    # all fulfilled, worst clarity -> 0.85 * 5
    assert llm_judge.judge_score(_verdicts(must=[True], must_not=[True]), 1) == 4.25
    assert llm_judge.judge_score(_verdicts(must=[True], must_not=[True]), 5) == 5.0


def test_score_is_zero_for_any_violated_must_not():
    assert llm_judge.judge_score(_verdicts(must=[True, True], must_not=[True, False]), 5) == 0.0


def test_score_is_zero_when_no_must_item_is_fulfilled():
    assert llm_judge.judge_score(_verdicts(must=[False, False], must_not=[True]), 5) == 0.0


def test_score_needs_a_must_item():
    with pytest.raises(ValueError):
        llm_judge.judge_score(_verdicts(must_not=[True]), 5)


# ---------------------------------------------------------------------------
# judge
# ---------------------------------------------------------------------------

def test_judge_sends_the_whole_checklist_in_one_call(monkeypatch):
    calls = _patch_judge(monkeypatch)
    result = _judge(question="QUESTION_X", answer="ANSWER_Z")
    assert len(calls) == 1
    prompt, schema = calls[0]
    assert "QUESTION_X" in prompt and "ANSWER_Z" in prompt
    assert "s1: MUST_A\ns2: MUST_B\ns3: NOT_C" in prompt
    assert schema["required"] == ["s1", "s2", "s3", "clarity"]
    assert result.score == 5.0 and result.reasoning is None
    assert result.model == llm_judge.JUDGE_MODEL


def test_judge_reports_failed_items(monkeypatch):
    _patch_judge(monkeypatch, applies={"MUST_B": False}, clarity=5)
    result = _judge()
    # content 2.5, clarity 5 points: 0.85 * 2.5 + 0.15 * 5
    assert result.score == 2.875
    assert result.reasoning == "Missing: MUST_B"


def test_judge_violation_scores_zero(monkeypatch):
    _patch_judge(monkeypatch, applies={"NOT_C": True})
    result = _judge()
    assert result.score == 0.0
    assert result.reasoning == "Violation: NOT_C"


def test_judge_raw_holds_the_verdicts(monkeypatch):
    _patch_judge(monkeypatch, applies={"NOT_C": True})
    checks = scoring.judge_checks(_judge().raw)
    assert [(c["kind"], c["criterion"], c["passed"]) for c in checks] == [
        ("must", "MUST_A", True), ("must", "MUST_B", True), ("must_not", "NOT_C", False),
    ]
    assert checks[0]["evidence"] == "about MUST_A"


@pytest.mark.parametrize("raw", [None, "", "not json", '{"correctness": 4}', "[1]"])
def test_judge_checks_of_other_results_is_none(raw):
    assert scoring.judge_checks(raw) is None


def test_judge_clarity_is_clamped(monkeypatch):
    _patch_judge(monkeypatch, clarity=99)
    assert _judge().clarity == 5.0


def _without_s3() -> str:
    data = json.loads(_reply())
    del data["s3"]
    return json.dumps(data)


@pytest.mark.parametrize("content", [
    "this is not json",
    "[true]",
    _without_s3(),                                          # one verdict missing
    _reply(applies={"NOT_C": "yes"}),                       # not a boolean
    _reply(clarity=None),
    _reply(clarity="good"),
    _reply(clarity=True),
])
def test_judge_unusable_output_is_a_judge_error(monkeypatch, content):
    # No made-up default: an invented score would end up in the statistics.
    _patch_judge(monkeypatch, content=content)
    with pytest.raises(scoring.JudgeError) as info:
        _judge()
    assert info.value.raw == content


def test_judge_error_without_a_response_has_no_raw(monkeypatch):
    _patch_judge(monkeypatch, error=ConnectionError("network down"))
    with pytest.raises(scoring.JudgeError) as info:
        _judge()
    assert info.value.raw is None


def test_judge_prompt_formats_without_leftover_placeholders():
    formatted = llm_judge._JUDGE_PROMPT.format(question="q", model_answer="m", statements="s1: c")
    assert '{"s1"' in formatted and "{statements}" not in formatted


def test_judge_prompt_hash_follows_the_prompt_text():
    expected = hashlib.sha256(llm_judge._JUDGE_PROMPT.encode("utf-8")).hexdigest()[:16]
    assert scoring.JUDGE_PROMPT_HASH == expected


def test_judge_call_asks_for_the_schema_with_a_fixed_seed(monkeypatch):
    sent = {}

    async def fake_post(path, payload):
        sent.update(payload)
        return {"message": {"content": "x"}}

    monkeypatch.setattr(llm_judge, "ollama_post", fake_post)
    schema = llm_judge._verdict_schema(2)
    asyncio.run(llm_judge._ollama_judge_call("p", schema))
    assert sent["format"] == schema
    assert sent["options"] == {"temperature": 0.0, "seed": llm_judge.JUDGE_SEED, "num_ctx": llm_judge.JUDGE_NUM_CTX}
    # evidence first: the judge writes it down before it decides
    assert list(schema["properties"]["s2"]["properties"]) == ["evidence", "applies"]


# ---------------------------------------------------------------------------
# score_detailed() dispatcher
# ---------------------------------------------------------------------------

def test_score_routes_final_answer():
    assert asyncio.run(_score("final_answer", "q", "Paris", "Answer: Paris")) == 5.0


def test_score_detailed_carries_judge_details_only_for_llm_judge(monkeypatch):
    detail = scoring.JudgeResult(3.5, [], 4.0, None, "m", "{}")

    async def fake_judge(question, rubric, answer):
        assert rubric == RUBRIC
        return detail

    monkeypatch.setattr(scoring, "judge", fake_judge)
    judged = asyncio.run(scoring.score_detailed("llm_judge", "q", "r", "a", rubric=RUBRIC))
    assert judged.score == 3.5 and judged.judge is detail
    plain = asyncio.run(scoring.score_detailed("label_match", "q", "fraud", "fraud"))
    assert plain.score == 5.0 and plain.judge is None


@pytest.mark.parametrize("rubric", [None, {"must": [], "must_not": ["x"]}])
def test_score_llm_judge_needs_a_checklist(rubric):
    with pytest.raises(ValueError):
        asyncio.run(_score("llm_judge", "q", "r", "a", rubric=rubric))


def test_score_routes_label_match():
    assert asyncio.run(_score("label_match", "q", "fraud", "Fraud.")) == 5.0


# ---------------------------------------------------------------------------
# label_match
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("answer", ["fraud", "Fraud.", "  FRAUD  "])
def test_label_match_accepts_the_bare_label(answer):
    assert scoring.label_match("fraud", answer) == 5.0


@pytest.mark.parametrize("answer", ["account_access", "Account access", "account-access."])
def test_label_match_treats_underscores_spaces_and_dashes_alike(answer):
    assert scoring.label_match("account_access", answer) == 5.0


@pytest.mark.parametrize("answer", ["not payments but fraud", "fraud or payments", "The queue is fraud", ""])
def test_label_match_rejects_anything_but_one_label(answer):
    # A classifier must commit to one label, so a mentioned label is not enough.
    assert scoring.label_match("fraud", answer) == 0.0


@pytest.mark.parametrize("reference, answer", [
    ("naïve", "Naïve!"),
    ("299792458", "299,792,458"),
    ("account access", "account\t  access"),
])
def test_label_match_normalises_case_punctuation_digit_groups_and_spaces(reference, answer):
    assert scoring.label_match(reference, answer) == 5.0


def test_label_match_accepts_alternatives():
    assert scoring.label_match("fraud|scam", "scam") == 5.0


def test_every_scoring_method_is_dispatched():
    for method in scoring.SCORING_METHODS:
        if method == "llm_judge":  # needs the judge, covered above
            continue
        if method == "unit_tests":  # covered in depth in test_unit_tests.py
            assert asyncio.run(_score(method, "q", "x", "x = 1", ["assert x == 1"])) == 5.0
            continue
        answer = "Answer: x" if method == "final_answer" else "x"
        assert asyncio.run(_score(method, "q", "x", answer)) == 5.0


def test_score_unknown_method_raises():
    with pytest.raises(ValueError):
        asyncio.run(_score("does_not_exist", "q", "r", "a"))
