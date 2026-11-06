"""
Tests for scoring.py.

No real embedding model and no network calls:
  - sentence-transformers is replaced by a fake embedder with fixed vectors.
  - Groq is replaced by a fake client that returns canned responses.
"""

import asyncio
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


class FakeGroqClient:
    """Mimics AsyncGroq.chat.completions.create. Returns `content` or raises `error`."""

    def __init__(self, content=None, error=None, calls=None):
        self._content = content
        self._error = error
        self.calls = calls if calls is not None else []
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self._error is not None:
            raise self._error
        message = types.SimpleNamespace(content=self._content)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])


def _patch_groq(monkeypatch, content=None, error=None):
    """Patch groq.AsyncGroq. Returns the list that records create() calls."""
    calls: list[dict] = []

    def factory(api_key):
        return FakeGroqClient(content=content, error=error, calls=calls)

    monkeypatch.setattr("groq.AsyncGroq", factory)
    return calls


SENTINEL_FALLBACK = 2.5


@pytest.fixture
def fallback_sentinel(monkeypatch):
    """Replace embedding_similarity so a fallback is visible as SENTINEL_FALLBACK."""
    monkeypatch.setattr(scoring, "embedding_similarity", lambda ref, ans: SENTINEL_FALLBACK)
    return SENTINEL_FALLBACK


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
# llm_judge: fallback paths
# ---------------------------------------------------------------------------

def test_judge_without_key_falls_back(monkeypatch, fallback_sentinel):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    calls = _patch_groq(monkeypatch, content='{"correctness": 5, "completeness": 5, "clarity": 5}')
    assert _judge() == fallback_sentinel
    assert calls == []  # Groq must not be called


def test_judge_empty_string_key_falls_back(monkeypatch, fallback_sentinel):
    monkeypatch.setenv("GROQ_API_KEY", "")
    calls = _patch_groq(monkeypatch, content='{"correctness": 5, "completeness": 5, "clarity": 5}')
    assert _judge() == fallback_sentinel
    assert calls == []


def test_judge_invalid_json_falls_back_without_raising(monkeypatch, fallback_sentinel):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    _patch_groq(monkeypatch, content="this is not json")
    assert _judge() == fallback_sentinel


def test_judge_text_around_json_falls_back(monkeypatch, fallback_sentinel):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    _patch_groq(monkeypatch, content='Here is the JSON: {"correctness": 4, "completeness": 4, "clarity": 4}')
    assert _judge() == fallback_sentinel


def test_judge_client_exception_falls_back(monkeypatch, fallback_sentinel):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    _patch_groq(monkeypatch, error=ConnectionError("network down"))
    assert _judge() == fallback_sentinel


# ---------------------------------------------------------------------------
# llm_judge: parsing and scoring
# ---------------------------------------------------------------------------

@pytest.fixture
def groq_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")


def test_judge_averages_three_criteria(monkeypatch, groq_key):
    _patch_groq(monkeypatch, content='{"correctness": 4, "completeness": 5, "clarity": 3}')
    assert _judge() == 4.0


def test_judge_parses_json_in_code_fences(monkeypatch, groq_key):
    _patch_groq(monkeypatch, content='```json\n{"correctness": 4, "completeness": 5, "clarity": 3}\n```')
    assert _judge() == 4.0


def test_judge_missing_criterion_defaults_to_three(monkeypatch, groq_key):
    _patch_groq(monkeypatch, content='{"correctness": 4, "completeness": 5}')
    assert _judge() == pytest.approx((4 + 5 + 3) / 3, abs=1e-3)


def test_judge_string_values_are_converted(monkeypatch, groq_key):
    _patch_groq(monkeypatch, content='{"correctness": "4", "completeness": "5", "clarity": "3"}')
    assert _judge() == 4.0


def test_judge_rounds_to_three_decimals(monkeypatch, groq_key):
    _patch_groq(monkeypatch, content='{"correctness": 4, "completeness": 4, "clarity": 5}')
    assert _judge() == 4.333


def test_judge_braces_inside_reasoning_are_fine(monkeypatch, groq_key):
    _patch_groq(monkeypatch, content='{"correctness": 4, "completeness": 4, "clarity": 4, "reasoning": "score {high}"}')
    assert _judge() == 4.0


def test_judge_clamps_out_of_range_scores(monkeypatch, groq_key):
    # 6 -> 5, 0 -> 1, 5 stays. Average (5 + 1 + 5) / 3 = 3.667
    _patch_groq(monkeypatch, content='{"correctness": 6, "completeness": 0, "clarity": 5}')
    assert _judge() == 3.667


def test_judge_result_always_within_one_to_five(monkeypatch, groq_key):
    _patch_groq(monkeypatch, content='{"correctness": 99, "completeness": -40, "clarity": 1000}')
    result = _judge()
    assert 1.0 <= result <= 5.0


def test_judge_prompt_contains_question_reference_and_answer(monkeypatch, groq_key):
    calls = _patch_groq(monkeypatch, content='{"correctness": 4, "completeness": 4, "clarity": 4}')
    _judge(question="QUESTION_X", reference="REFERENCE_Y", answer="ANSWER_Z")
    prompt = calls[0]["messages"][0]["content"]
    assert "QUESTION_X" in prompt
    assert "REFERENCE_Y" in prompt
    assert "ANSWER_Z" in prompt
    assert "{question}" not in prompt and "{reference}" not in prompt


def test_judge_prompt_file_loads():
    assert scoring._JUDGE_PROMPT_PATH.exists()
    formatted = scoring._JUDGE_PROMPT.format(question="q", reference="r", model_answer="m")
    assert '{"correctness"' in formatted


def test_groq_client_constructs_without_mock():
    # Regression guard: groq 0.9.0 + httpx 0.28 raised TypeError ("proxies") here.
    # This test uses the real AsyncGroq on purpose and makes no network call.
    from groq import AsyncGroq

    client = AsyncGroq(api_key="test-key")
    assert client is not None



# ---------------------------------------------------------------------------
# score() dispatcher
# ---------------------------------------------------------------------------

def test_score_routes_exact_match():
    assert asyncio.run(scoring.score("exact_match", "q", "Paris", "paris")) == 5.0


def test_score_routes_embedding_similarity(monkeypatch):
    monkeypatch.setattr(scoring, "_get_embedder", lambda: FakeEmbedder({"x": [1.0, 0.0]}))
    assert asyncio.run(scoring.score("embedding_similarity", "q", "x", "x")) == pytest.approx(5.0)


def test_score_routes_llm_judge(monkeypatch):
    async def fake_judge(question, reference, answer):
        return 3.5

    monkeypatch.setattr(scoring, "llm_judge", fake_judge)
    assert asyncio.run(scoring.score("llm_judge", "q", "r", "a")) == 3.5


def test_score_unknown_method_raises():
    with pytest.raises(ValueError):
        asyncio.run(scoring.score("does_not_exist", "q", "r", "a"))
