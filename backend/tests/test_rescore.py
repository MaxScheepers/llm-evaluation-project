"""
Tests for evaluator.rescore_judge_errors: results the judge failed on are scored again
from their stored answers, without calling a model. Temporary database, fake scoring.
"""

import asyncio
import json

import pytest

import database as db
import evaluator
from models import ModelResponse
from scoring import JudgeError, ScoredAnswer

TASK = {"id": "s1", "category": "summarization", "prompt": "p", "reference_answer": "r",
        "scoring_method": "llm_judge", "must": ["m"]}


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "eval.db")
    folder = tmp_path / "datasets"
    folder.mkdir()
    (folder / "main.json").write_text(json.dumps([TASK]), encoding="utf-8")
    monkeypatch.setattr(evaluator, "DATASETS_DIR", folder)
    db.init_db()
    evaluator.sync_tasks()
    db.upsert_model("m1", "m1", "openrouter", "cloud")


def _run_with_judge_error(**run):
    run_id = db.create_run(dataset="main", judge_model=evaluator.JUDGE_MODEL,
                           judge_prompt_hash=evaluator.JUDGE_PROMPT_HASH, **run)
    db.insert_result(run_id, "m1", "s1", 0, "the answer", None, 10.0, status="judge_error",
                     error_message="JudgeError: 429", judge_cost_usd=0.01,
                     task_hash=evaluator.task_hash(TASK))
    db.finish_run(run_id, "completed")
    return run_id


def _scoring(monkeypatch, outcome):
    seen = []

    async def fake_score(**kw):
        seen.append(kw["model_answer"])
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(evaluator, "score_detailed", fake_score)
    return seen


def _only_result(run_id):
    [row] = db.get_run_results(run_id)
    return row


def test_a_judge_error_gets_its_score_from_the_stored_answer(env, monkeypatch):
    run_id = _run_with_judge_error()
    seen = _scoring(monkeypatch, ScoredAnswer(4.0, note="n"))
    assert asyncio.run(evaluator.rescore_judge_errors(run_id)) == (1, 0)
    row = _only_result(run_id)
    assert seen == ["the answer"]
    assert (row["status"], row["quality_score"], row["error_message"], row["score_note"]) == ("ok", 4.0, None, "n")
    assert row["latency_ms"] == 10.0  # the model's measurements stay


def test_a_second_failure_stays_an_error_and_adds_the_cost(env, monkeypatch):
    run_id = _run_with_judge_error()
    _scoring(monkeypatch, JudgeError("HTTPStatusError: 429", cost_usd=0.02))
    assert asyncio.run(evaluator.rescore_judge_errors(run_id)) == (0, 1)
    row = _only_result(run_id)
    assert row["status"] == "judge_error" and row["quality_score"] is None
    assert row["judge_cost_usd"] == pytest.approx(0.03)


def test_a_run_of_another_judge_is_not_rescored(env, monkeypatch):
    run_id = db.create_run(dataset="main", judge_model="other/judge",
                           judge_prompt_hash=evaluator.JUDGE_PROMPT_HASH)
    _scoring(monkeypatch, ScoredAnswer(5.0))
    with pytest.raises(ValueError, match="mix"):
        asyncio.run(evaluator.rescore_judge_errors(run_id))


def test_a_changed_task_is_not_rescored(env, monkeypatch):
    run_id = _run_with_judge_error()
    db.upsert_tasks([{**TASK, "prompt": "edited"}])
    seen = _scoring(monkeypatch, ScoredAnswer(5.0))
    assert asyncio.run(evaluator.rescore_judge_errors(run_id)) == (0, 1)
    assert seen == [] and _only_result(run_id)["status"] == "judge_error"


class FakeModel:
    model_id, provider, model_type = "m1", "openrouter", "cloud"

    async def generate(self, prompt):
        return ModelResponse(text="answer", latency_ms=1.0)


def test_a_run_rescores_its_judge_errors_before_it_completes(env, monkeypatch):
    outcomes = [JudgeError("HTTPStatusError: 429"), ScoredAnswer(3.0)]

    async def fake_score(**kw):
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(evaluator, "score_detailed", fake_score)
    run_id = asyncio.run(evaluator.run_evaluation("main", models=[FakeModel()], tasks_per_category=None,
                                                  warm_up=False))
    row = _only_result(run_id)
    assert (row["status"], row["quality_score"]) == ("ok", 3.0)
    assert db.get_run(run_id)["status"] == "completed"


def test_only_scoring_columns_can_be_updated(env):
    with pytest.raises(ValueError, match="model_answer"):
        db.update_scored_result(1, model_answer="x")
