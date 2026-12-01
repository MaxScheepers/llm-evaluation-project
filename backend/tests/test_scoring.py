"""
Tests for scoring.py.

No network calls: the Ollama judge call is replaced by a fake that returns canned responses.
"""

import asyncio
import hashlib
import json

import pytest

import scoring

RUBRIC = {"must": ["MUST_A", "MUST_B"], "must_not": ["NOT_C"]}


def _reply(applies=None, clarity=5):
    """The judge's JSON for RUBRIC; by default every "must" applies and no "must_not" does."""
    verdicts = {"MUST_A": True, "MUST_B": True, "NOT_C": False, **(applies or {})}
    entries = {f"s{n}": {"evidence": f"about {name}", "applies": value}
               for n, (name, value) in enumerate(verdicts.items(), 1)}
    return json.dumps({**entries, "clarity": clarity})


def _patch_judge(monkeypatch, applies=None, clarity=5, content=None, error=None):
    """
    Patch scoring._ollama_judge_call; `content` replaces the reply built by _reply.
    Returns the list that records (prompt, schema).
    """
    calls: list[tuple[str, dict]] = []

    async def fake(prompt, schema):
        calls.append((prompt, schema))
        if error is not None:
            raise error
        return content if content is not None else _reply(applies, clarity)

    monkeypatch.setattr(scoring, "_ollama_judge_call", fake)
    return calls


def _judge(question="q", answer="a", rubric=RUBRIC):
    return asyncio.run(scoring.judge(question, rubric, answer))


# ---------------------------------------------------------------------------
# exact_match
# ---------------------------------------------------------------------------

def test_exact_match_ignores_case_and_punctuation():
    assert scoring.exact_match("Paris", "The capital is paris.") == 5.0


def test_exact_match_no_match_returns_zero():
    assert scoring.exact_match("Paris", "Berlin") == 0.0


def test_exact_match_collapses_whitespace():
    assert scoring.exact_match("New   York", "new york") == 5.0
    assert scoring.exact_match("New\tYork", "new\nyork") == 5.0


def test_exact_match_empty_reference_always_matches():
    # Empty string is a substring of everything. Documents current behaviour.
    assert scoring.exact_match("", "anything") == 5.0


def test_exact_match_empty_answer_never_matches_non_empty_reference():
    assert scoring.exact_match("paris", "") == 0.0


def test_exact_match_both_empty_matches():
    assert scoring.exact_match("", "") == 5.0


def test_exact_match_accepts_alternatives():
    assert scoring.exact_match("8|eight", "There are eight planets.") == 5.0
    assert scoring.exact_match("8|eight", "There are 8 planets.") == 5.0
    assert scoring.exact_match("8|eight", "There are nine planets.") == 0.0


def test_exact_match_requires_whole_words():
    assert scoring.exact_match("Au", "The symbol is Au.") == 5.0
    assert scoring.exact_match("Au", "Silver is Ag because it is shiny.") == 0.0
    assert scoring.exact_match("1945", "It ended in 19450.") == 0.0


def test_exact_match_joins_digit_groups():
    assert scoring.exact_match("299792458", "299 792 458 m/s") == 5.0
    assert scoring.exact_match("299792458", "299,792,458 m/s") == 5.0
    assert scoring.exact_match("299792458", "about 300 000 000 m/s") == 0.0


def test_exact_match_keeps_umlauts():
    assert scoring.exact_match("naïve", "Naïve!") == 5.0
    assert scoring.exact_match("Müller", "herr müller") == 5.0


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
    assert result.score == 5.0 and result.note is None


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


# ---------------------------------------------------------------------------
# judge_score
# ---------------------------------------------------------------------------

def _verdicts(must=(), must_not=()):
    """Verdicts from pass flags: True means the item is passed."""
    return [scoring.CriterionVerdict("must", "m", ok, "") for ok in must] + [
        scoring.CriterionVerdict("must_not", "n", not ok, "") for ok in must_not
    ]


def test_score_is_85_percent_content_and_15_percent_clarity():
    # 2 of 4 -> content 2.5; clarity 3 -> 2.5 points
    assert scoring.judge_score(_verdicts(must=[True, True, False, False]), 3) == 2.5
    # all fulfilled, worst clarity -> 0.85 * 5
    assert scoring.judge_score(_verdicts(must=[True], must_not=[True]), 1) == 4.25
    assert scoring.judge_score(_verdicts(must=[True], must_not=[True]), 5) == 5.0


def test_score_is_zero_for_any_violated_must_not():
    assert scoring.judge_score(_verdicts(must=[True, True], must_not=[True, False]), 5) == 0.0


def test_score_is_zero_when_no_must_item_is_fulfilled():
    assert scoring.judge_score(_verdicts(must=[False, False], must_not=[True]), 5) == 0.0


def test_score_needs_a_must_item():
    with pytest.raises(ValueError):
        scoring.judge_score(_verdicts(must_not=[True]), 5)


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
    assert result.model == scoring.JUDGE_MODEL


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
    formatted = scoring._JUDGE_PROMPT.format(question="q", model_answer="m", statements="s1: c")
    assert '{"s1"' in formatted and "{statements}" not in formatted


def test_judge_prompt_hash_follows_the_prompt_text():
    expected = hashlib.sha256(scoring._JUDGE_PROMPT.encode("utf-8")).hexdigest()[:16]
    assert scoring.JUDGE_PROMPT_HASH == expected


def test_judge_call_asks_for_the_schema_with_a_fixed_seed(monkeypatch):
    sent = {}

    async def fake_post(path, payload):
        sent.update(payload)
        return {"message": {"content": "x"}}

    monkeypatch.setattr(scoring, "ollama_post", fake_post)
    schema = scoring._verdict_schema(2)
    asyncio.run(scoring._ollama_judge_call("p", schema))
    assert sent["format"] == schema
    assert sent["options"] == {"temperature": 0.0, "seed": scoring.JUDGE_SEED, "num_ctx": scoring.JUDGE_NUM_CTX}
    # evidence first: the judge writes it down before it decides
    assert list(schema["properties"]["s2"]["properties"]) == ["evidence", "applies"]


# ---------------------------------------------------------------------------
# score() dispatcher
# ---------------------------------------------------------------------------

def test_score_routes_exact_match():
    assert asyncio.run(scoring.score("exact_match", "q", "Paris", "paris")) == 5.0


def test_score_routes_final_answer():
    assert asyncio.run(scoring.score("final_answer", "q", "Paris", "Answer: Paris")) == 5.0


def test_score_detailed_carries_judge_details_only_for_llm_judge(monkeypatch):
    detail = scoring.JudgeResult(3.5, [], 4.0, None, "m", "{}")

    async def fake_judge(question, rubric, answer):
        assert rubric == RUBRIC
        return detail

    monkeypatch.setattr(scoring, "judge", fake_judge)
    judged = asyncio.run(scoring.score_detailed("llm_judge", "q", "r", "a", rubric=RUBRIC))
    assert judged.score == 3.5 and judged.judge is detail
    plain = asyncio.run(scoring.score_detailed("exact_match", "q", "Paris", "paris"))
    assert plain.score == 5.0 and plain.judge is None


@pytest.mark.parametrize("rubric", [None, {"must": [], "must_not": ["x"]}])
def test_score_llm_judge_needs_a_checklist(rubric):
    with pytest.raises(ValueError):
        asyncio.run(scoring.score("llm_judge", "q", "r", "a", rubric=rubric))


def test_score_routes_label_match():
    assert asyncio.run(scoring.score("label_match", "q", "fraud", "Fraud.")) == 5.0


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
    # exact_match would count these as hits; a classifier must commit to one label
    assert scoring.label_match("fraud", answer) == 0.0


def test_label_match_accepts_alternatives():
    assert scoring.label_match("fraud|scam", "scam") == 5.0


def test_every_scoring_method_is_dispatched():
    for method in scoring.SCORING_METHODS:
        if method == "llm_judge":  # needs the judge, covered above
            continue
        if method == "unit_tests":  # covered in depth in test_unit_tests.py
            assert asyncio.run(scoring.score(method, "q", "x", "x = 1", ["assert x == 1"])) == 5.0
            continue
        answer = "Answer: x" if method == "final_answer" else "x"
        assert asyncio.run(scoring.score(method, "q", "x", answer)) == 5.0


def test_score_unknown_method_raises():
    with pytest.raises(ValueError):
        asyncio.run(scoring.score("does_not_exist", "q", "r", "a"))
