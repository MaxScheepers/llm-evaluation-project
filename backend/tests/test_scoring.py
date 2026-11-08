"""
Tests for scoring.py.

No real embedding model and no network calls:
  - sentence-transformers is replaced by a fake embedder with fixed vectors.
  - The Ollama judge call is replaced by a fake that returns canned responses.
"""

import asyncio
import threading
import types

import numpy as np
import pytest

import scoring


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class FakeEmbedder:
    """Returns fixed vectors for known texts."""

    def __init__(self, table: dict[str, list[float]]):
        self.table = table

    def encode(self, texts):
        return np.array([self.table[t] for t in texts], dtype=float)


def _patch_judge(monkeypatch, content=None, error=None):
    """Patch scoring._ollama_judge_call. Returns the list that records prompts."""
    calls: list[str] = []

    async def fake(prompt):
        calls.append(prompt)
        if error is not None:
            raise error
        return content

    monkeypatch.setattr(scoring, "_ollama_judge_call", fake)
    return calls


def _judge(question="q", reference="r", answer="a") -> float:
    return asyncio.run(scoring.llm_judge(question, reference, answer))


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
# _cosine_similarity
# ---------------------------------------------------------------------------

def test_cosine_zero_vector_returns_zero():
    assert scoring._cosine_similarity(np.zeros(3), np.array([1.0, 2.0, 3.0])) == 0.0


def test_cosine_identical_vectors_return_one():
    v = np.array([1.0, 2.0, 3.0])
    assert scoring._cosine_similarity(v, v) == pytest.approx(1.0)


def test_cosine_opposite_vectors_return_minus_one():
    v = np.array([1.0, 0.0])
    assert scoring._cosine_similarity(v, -v) == pytest.approx(-1.0)


# ---------------------------------------------------------------------------
# embedding_similarity (fake embedder, no model download)
# ---------------------------------------------------------------------------

def test_embedding_identical_text_scores_five(monkeypatch):
    monkeypatch.setattr(scoring, "_get_embedder", lambda: FakeEmbedder({"x": [1.0, 0.0]}))
    assert scoring.embedding_similarity("x", "x") == pytest.approx(5.0)


def test_embedding_identical_scores_higher_than_unrelated(monkeypatch):
    table = {"cat": [1.0, 0.0], "feline": [0.9, 0.1], "car": [0.0, 1.0]}
    monkeypatch.setattr(scoring, "_get_embedder", lambda: FakeEmbedder(table))
    same = scoring.embedding_similarity("cat", "cat")
    unrelated = scoring.embedding_similarity("cat", "car")
    assert 0.0 <= unrelated <= 5.0
    assert same > unrelated


def test_embedding_negative_similarity_clamped_to_zero(monkeypatch):
    monkeypatch.setattr(scoring, "_get_embedder", lambda: FakeEmbedder({"a": [1.0, 0.0], "b": [-1.0, 0.0]}))
    assert scoring.embedding_similarity("a", "b") == 0.0


def test_embedding_empty_strings_do_not_raise(monkeypatch):
    monkeypatch.setattr(scoring, "_get_embedder", lambda: FakeEmbedder({"": [1.0, 0.0], "x": [1.0, 0.0]}))
    result = scoring.embedding_similarity("", "x")
    assert 0.0 <= result <= 5.0


# ---------------------------------------------------------------------------
# llm_judge: failure paths (no fallback, JudgeError instead)
# ---------------------------------------------------------------------------

def test_judge_invalid_json_raises_judge_error(monkeypatch):
    _patch_judge(monkeypatch, content="this is not json")
    with pytest.raises(scoring.JudgeError):
        _judge()


def test_judge_text_around_json_raises_judge_error(monkeypatch):
    _patch_judge(monkeypatch, content='Here is the JSON: {"correctness": 4, "completeness": 4, "clarity": 4}')
    with pytest.raises(scoring.JudgeError):
        _judge()


def test_judge_client_exception_raises_judge_error(monkeypatch):
    _patch_judge(monkeypatch, error=ConnectionError("network down"))
    with pytest.raises(scoring.JudgeError):
        _judge()


def test_judge_failure_does_not_call_embedding(monkeypatch):
    def boom(ref, ans):
        raise AssertionError("embedding must not be used as a fallback")

    monkeypatch.setattr(scoring, "embedding_similarity", boom)
    _patch_judge(monkeypatch, error=TimeoutError("slow"))
    with pytest.raises(scoring.JudgeError):
        _judge()


# ---------------------------------------------------------------------------
# llm_judge: parsing and scoring
# ---------------------------------------------------------------------------

def test_judge_averages_three_criteria(monkeypatch):
    _patch_judge(monkeypatch, content='{"correctness": 4, "completeness": 5, "clarity": 3}')
    assert _judge() == 4.0


def test_judge_parses_json_in_code_fences(monkeypatch):
    _patch_judge(monkeypatch, content='```json\n{"correctness": 4, "completeness": 5, "clarity": 3}\n```')
    assert _judge() == 4.0


def test_judge_missing_criterion_defaults_to_three(monkeypatch):
    _patch_judge(monkeypatch, content='{"correctness": 4, "completeness": 5}')
    assert _judge() == pytest.approx((4 + 5 + 3) / 3, abs=1e-3)


def test_judge_string_values_are_converted(monkeypatch):
    _patch_judge(monkeypatch, content='{"correctness": "4", "completeness": "5", "clarity": "3"}')
    assert _judge() == 4.0


def test_judge_rounds_to_three_decimals(monkeypatch):
    _patch_judge(monkeypatch, content='{"correctness": 4, "completeness": 4, "clarity": 5}')
    assert _judge() == 4.333


def test_judge_braces_inside_reasoning_are_fine(monkeypatch):
    _patch_judge(monkeypatch, content='{"correctness": 4, "completeness": 4, "clarity": 4, "reasoning": "score {high}"}')
    assert _judge() == 4.0


def test_judge_clamps_out_of_range_scores(monkeypatch):
    # 6 -> 5, 0 -> 1, 5 stays. Average (5 + 1 + 5) / 3 = 3.667
    _patch_judge(monkeypatch, content='{"correctness": 6, "completeness": 0, "clarity": 5}')
    assert _judge() == 3.667


def test_judge_result_always_within_one_to_five(monkeypatch):
    _patch_judge(monkeypatch, content='{"correctness": 99, "completeness": -40, "clarity": 1000}')
    result = _judge()
    assert 1.0 <= result <= 5.0


def test_judge_prompt_contains_question_reference_and_answer(monkeypatch):
    calls = _patch_judge(monkeypatch, content='{"correctness": 4, "completeness": 4, "clarity": 4}')
    _judge(question="QUESTION_X", reference="REFERENCE_Y", answer="ANSWER_Z")
    prompt = calls[0]
    assert "QUESTION_X" in prompt
    assert "REFERENCE_Y" in prompt
    assert "ANSWER_Z" in prompt
    assert "{question}" not in prompt and "{reference}" not in prompt


def _judge_detail(**kw):
    return asyncio.run(scoring.judge(kw.get("question", "q"), kw.get("reference", "r"), kw.get("answer", "a")))


def test_judge_returns_criteria_reasoning_model_and_raw(monkeypatch):
    content = '{"correctness": 4, "completeness": 5, "clarity": 3, "reasoning": " Fine answer. "}'
    _patch_judge(monkeypatch, content=content)
    result = _judge_detail()
    assert (result.correctness, result.completeness, result.clarity) == (4.0, 5.0, 3.0)
    assert result.score == 4.0
    assert result.reasoning == "Fine answer."
    assert result.model == scoring.JUDGE_MODEL
    assert result.raw == content


def test_judge_missing_reasoning_is_none(monkeypatch):
    _patch_judge(monkeypatch, content='{"correctness": 4, "completeness": 4, "clarity": 4}')
    assert _judge_detail().reasoning is None


def test_judge_error_keeps_the_raw_output(monkeypatch):
    _patch_judge(monkeypatch, content="this is not json")
    with pytest.raises(scoring.JudgeError) as info:
        _judge()
    assert info.value.raw == "this is not json"


def test_judge_error_without_a_response_has_no_raw(monkeypatch):
    _patch_judge(monkeypatch, error=ConnectionError("network down"))
    with pytest.raises(scoring.JudgeError) as info:
        _judge()
    assert info.value.raw is None


def test_judge_prompt_file_loads():
    assert scoring._JUDGE_PROMPT_PATH.exists()
    formatted = scoring._JUDGE_PROMPT.format(question="q", reference="r", model_answer="m")
    assert '{"correctness"' in formatted



# ---------------------------------------------------------------------------
# score() dispatcher
# ---------------------------------------------------------------------------

def test_score_routes_exact_match():
    assert asyncio.run(scoring.score("exact_match", "q", "Paris", "paris")) == 5.0


def test_score_routes_embedding_similarity(monkeypatch):
    monkeypatch.setattr(scoring, "_get_embedder", lambda: FakeEmbedder({"x": [1.0, 0.0]}))
    assert asyncio.run(scoring.score("embedding_similarity", "q", "x", "x")) == pytest.approx(5.0)


def test_embedding_scoring_runs_off_the_event_loop_thread(monkeypatch):
    seen = {}

    class ThreadRecordingEmbedder(FakeEmbedder):
        def encode(self, texts):
            seen["thread"] = threading.current_thread()
            return super().encode(texts)

    monkeypatch.setattr(scoring, "_get_embedder", lambda: ThreadRecordingEmbedder({"x": [1.0, 0.0]}))
    asyncio.run(scoring.score("embedding_similarity", "q", "x", "x"))
    assert seen["thread"] is not threading.main_thread()


def test_score_routes_llm_judge(monkeypatch):
    async def fake_judge(question, reference, answer):
        return scoring.JudgeResult(3.5, 4.0, 3.0, 3.5, "ok", "m", "{}")

    monkeypatch.setattr(scoring, "judge", fake_judge)
    assert asyncio.run(scoring.score("llm_judge", "q", "r", "a")) == 3.5


def test_score_detailed_carries_judge_details_only_for_llm_judge(monkeypatch):
    detail = scoring.JudgeResult(3.5, 4.0, 3.0, 3.5, "ok", "m", "{}")

    async def fake_judge(question, reference, answer):
        return detail

    monkeypatch.setattr(scoring, "judge", fake_judge)
    judged = asyncio.run(scoring.score_detailed("llm_judge", "q", "r", "a"))
    assert judged.score == 3.5 and judged.judge is detail
    plain = asyncio.run(scoring.score_detailed("exact_match", "q", "Paris", "paris"))
    assert plain.score == 5.0 and plain.judge is None


def test_score_unknown_method_raises():
    with pytest.raises(ValueError):
        asyncio.run(scoring.score("does_not_exist", "q", "r", "a"))


def test_judge_prompt_hash_follows_the_prompt_text():
    import hashlib
    assert len(scoring.JUDGE_PROMPT_HASH) == 16
    expected = hashlib.sha256(scoring._JUDGE_PROMPT.encode("utf-8")).hexdigest()[:16]
    assert scoring.JUDGE_PROMPT_HASH == expected


def test_judge_prompt_caps_correctness_for_forbidden_behaviour():
    assert "caps correctness at 2" in scoring._JUDGE_PROMPT
