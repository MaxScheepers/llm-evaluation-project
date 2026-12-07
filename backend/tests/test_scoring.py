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


def _reply(applies=None):
    """The judge's JSON for RUBRIC; by default every "must" applies and no "must_not" does."""
    verdicts = {"MUST_A": True, "MUST_B": True, "NOT_C": False, **(applies or {})}
    entries = {f"s{n}": {"evidence": f"about {name}", "applies": value}
               for n, (name, value) in enumerate(verdicts.items(), 1)}
    return json.dumps(entries)


def _patch_judge(monkeypatch, applies=None, content=None, error=None):
    """
    Patch llm_judge._ollama_judge_call; `content` replaces the reply built by _reply.
    Returns the list that records (prompt, schema).
    """
    calls: list[tuple[str, dict]] = []

    async def fake(prompt, schema):
        calls.append((prompt, schema))
        if error is not None:
            raise error
        return content if content is not None else _reply(applies)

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
    ("60", "Answer: 65 km/h", "extra_text"),
    ("Canberra", "Answer: Sydney, not Canberra", "extra_text"),
    ("5", "Answer: 50", "wrong_value"),
    ("1945", "Answer: 19450", "wrong_value"),
])
def test_final_answer_names_the_preliminary_failure(reference, reply, failure_type):
    result = scoring.final_answer(reference, reply)
    assert result.score == 0.0 and result.failure_type == failure_type
    assert scoring.needs_extraction(result) is (failure_type != "wrong_value")


# ---------------------------------------------------------------------------
# format failures: the judge reads the value, the code compares it
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method, reference, reply, read, score, failure_type", [
    # right value, wrong format
    ("final_answer", "Canberra", "It is Canberra.", "Canberra", 3.0, "missing_line"),
    ("final_answer", "60", "Answer: 60 km/h", "60", 3.0, "extra_text"),
    ("final_answer", "11 AM|11:00", "It arrives at 11:00.", "11:00", 3.0, "missing_line"),
    ("final_answer", "299792458", "It is 299,792,458 m/s.", "299792458", 3.0, "missing_line"),
    ("label_match", "fraud", "The queue is fraud.", "fraud", 3.0, "extra_text"),
    ("label_match", "account_access", "Label: account access", "account_access", 3.0, "extra_text"),
    # wrong value
    ("final_answer", "Canberra", "Answer: Sydney, not Canberra", "Sydney", 0.0, "extra_text"),
    ("final_answer", "Canberra", "Answer: Sydney", "Sydney", 0.0, "wrong_value"),
    ("final_answer", "Everest", "Everest is tallest.\nAnswer: 8,848\n(height)", "8,848", 0.0, "missing_line"),
    ("final_answer", "Canberra", "Canberra or Sydney.", None, 0.0, "missing_line"),
    ("label_match", "fraud", "not fraud but payments", "payments", 0.0, "extra_text"),
    # a judge that answers the task itself earns the model nothing
    ("final_answer", "Canberra", "Answer: Sydney, I think", "Canberra", 0.0, "extra_text"),
    ("final_answer", "Canberra", "I do not know.", "Canberra", 0.0, "missing_line"),
    ("final_answer", "5", "It is 50.", "5", 0.0, "missing_line"),
    ("label_match", "fraud", "I cannot tell.", "fraud", 0.0, "extra_text"),
])
def test_score_extracted(method, reference, reply, read, score, failure_type):
    result = scoring.score_extracted(method, reference, reply, read)
    assert (result.score, result.failure_type) == (score, failure_type)


def _patch_extract(monkeypatch, value="fraud", committed=True, content=None):
    calls: list[str] = []

    async def fake(prompt, schema):
        calls.append(prompt)
        return content if content is not None else json.dumps(
            {"evidence": "e", "committed": committed, "value": value})

    monkeypatch.setattr(llm_judge, "_ollama_judge_call", fake)
    return calls


def test_a_format_failure_asks_the_judge_without_the_reference(monkeypatch):
    calls = _patch_extract(monkeypatch, value="payments")
    result = asyncio.run(scoring.score_detailed("label_match", "QUESTION_X", "secretlabel", "I pick payments"))
    assert len(calls) == 1 and "QUESTION_X" in calls[0] and "secretlabel" not in calls[0]
    assert result.score == 0.0 and result.extraction.value == "payments"


@pytest.mark.parametrize("method, reference, reply", [
    ("final_answer", "Paris", "Answer: Paris"),
    ("final_answer", "5", "Answer: 7"),
    ("label_match", "fraud", "fraud"),
    ("label_match", "fraud", "payments"),
])
def test_clear_cases_need_no_judge(monkeypatch, method, reference, reply):
    calls = _patch_extract(monkeypatch)
    assert scoring.may_call_judge(method, reference, reply) is False
    asyncio.run(scoring.score_detailed(method, "q", reference, reply))
    assert calls == []


def test_an_uncommitted_reply_scores_zero(monkeypatch):
    _patch_extract(monkeypatch, value="fraud", committed=False)
    result = asyncio.run(scoring.score_detailed("label_match", "q", "fraud", "fraud or payments"))
    assert result.score == 0.0 and result.extraction.value is None


@pytest.mark.parametrize("content", ["nope", "[1]", '{"value": "x"}', '{"committed": "yes", "value": "x"}'])
def test_unusable_extraction_is_a_judge_error(monkeypatch, content):
    _patch_extract(monkeypatch, content=content)
    with pytest.raises(scoring.JudgeError):
        asyncio.run(scoring.score_detailed("label_match", "q", "fraud", "it is fraud"))


# ---------------------------------------------------------------------------
# judge_score
# ---------------------------------------------------------------------------

def _verdicts(must=(), must_not=()):
    """Verdicts from pass flags: True means the item is passed."""
    return [llm_judge.CriterionVerdict("must", "m", ok, "") for ok in must] + [
        llm_judge.CriterionVerdict("must_not", "n", not ok, "") for ok in must_not
    ]


def test_score_is_the_share_of_fulfilled_must_items():
    assert llm_judge.judge_score(_verdicts(must=[True, True, False, False])) == 2.5
    assert llm_judge.judge_score(_verdicts(must=[True], must_not=[True])) == 5.0


def test_score_is_zero_for_any_violated_must_not():
    assert llm_judge.judge_score(_verdicts(must=[True, True], must_not=[True, False])) == 0.0


def test_score_is_zero_when_no_must_item_is_fulfilled():
    assert llm_judge.judge_score(_verdicts(must=[False, False], must_not=[True])) == 0.0


def test_score_needs_a_must_item():
    with pytest.raises(ValueError):
        llm_judge.judge_score(_verdicts(must_not=[True]))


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
    assert schema["required"] == ["s1", "s2", "s3"]
    assert result.score == 5.0 and result.reasoning is None
    assert result.model == llm_judge.JUDGE_MODEL


def test_judge_reports_failed_items(monkeypatch):
    _patch_judge(monkeypatch, applies={"MUST_B": False})
    result = _judge()
    assert result.score == 2.5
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


def _without_s3() -> str:
    data = json.loads(_reply())
    del data["s3"]
    return json.dumps(data)


@pytest.mark.parametrize("content", [
    "this is not json",
    "[true]",
    _without_s3(),                                          # one verdict missing
    _reply(applies={"NOT_C": "yes"}),                       # not a boolean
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
    prompts = llm_judge._JUDGE_PROMPT + llm_judge._EXTRACT_PROMPT
    expected = hashlib.sha256(prompts.encode("utf-8")).hexdigest()[:16]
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
    detail = scoring.JudgeResult(3.5, [], None, "m", "{}")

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

def _label(reference, answer):
    return scoring.label_match(reference, answer).score


@pytest.mark.parametrize("answer", ["fraud", "Fraud.", "  FRAUD  "])
def test_label_match_accepts_the_bare_label(answer):
    assert _label("fraud", answer) == 5.0


@pytest.mark.parametrize("answer", ["account_access", "Account access", "account-access."])
def test_label_match_treats_underscores_spaces_and_dashes_alike(answer):
    assert _label("account_access", answer) == 5.0


@pytest.mark.parametrize("answer", ["not payments but fraud", "fraud or payments", "The queue is fraud", ""])
def test_label_match_rejects_anything_but_one_label(answer):
    # A classifier must commit to one label, so a mentioned label is not enough.
    assert _label("fraud", answer) == 0.0


@pytest.mark.parametrize("reference, answer", [
    ("naïve", "Naïve!"),
    ("299792458", "299,792,458"),
    ("account access", "account\t  access"),
])
def test_label_match_normalises_case_punctuation_digit_groups_and_spaces(reference, answer):
    assert _label(reference, answer) == 5.0


def test_label_match_accepts_alternatives():
    assert _label("fraud|scam", "scam") == 5.0


def test_label_match_tells_a_wrong_label_from_a_wordy_reply():
    assert scoring.label_match("fraud", "payments").failure_type == "wrong_value"
    assert scoring.label_match("fraud", "It is fraud").failure_type == "extra_text"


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
