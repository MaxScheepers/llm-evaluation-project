"""
Tests for the rotating task selection: a run limited to n tasks per category takes the
tasks covered least by comparable runs, so small runs walk through the whole dataset.
Uses a temporary SQLite file and dataset directory, fake models and fake scoring.
"""

import asyncio
import json

import pytest

import database as db
import evaluator
from models import ModelResponse
from scoring import SCORING_VERSION, ScoredAnswer


class FakeModel:
    model_type = "cloud"

    def __init__(self, model_id):
        self.model_id = model_id
        self.provider = "groq"

    async def generate(self, prompt):
        return ModelResponse(text="answer", latency_ms=1.0, model_id=self.model_id)


def _task(task_id, category):
    return {"id": task_id, "category": category, "prompt": "p",
            "reference_answer": "r", "scoring_method": "exact_match"}


# Two categories of different size: 5 tasks in "a", 3 in "b".
DATASET = [_task(f"a{i}", "a") for i in range(5)] + [_task(f"b{i}", "b") for i in range(3)]


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Empty database, one dataset "main" (plus "other"), scoring always 5."""
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "eval.db")
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    (datasets / "main.json").write_text(json.dumps(DATASET), encoding="utf-8")
    (datasets / "other.json").write_text(json.dumps([_task("o1", "a"), _task("o2", "a")]), encoding="utf-8")
    monkeypatch.setattr(evaluator, "DATASETS_DIR", datasets)

    async def fake_score(**kw):
        return ScoredAnswer(5.0)

    monkeypatch.setattr(evaluator, "score_detailed", fake_score)
    db.init_db()


def _run(n, dataset="main", models=("m1",)):
    """A real (fake-model) run; returns the task ids it evaluated per model."""
    run_id = asyncio.run(evaluator.run_evaluation(
        dataset, models=[FakeModel(m) for m in models], repetitions=1,
        tasks_per_category=n, warm_up=False,
    ))
    per_model: dict[str, list[str]] = {}
    for r in db.get_run_results(run_id):
        per_model.setdefault(r["model_id"], []).append(r["task_id"])
    return run_id, per_model


def _plan_ids(n, dataset="main"):
    return evaluator.plan_run([FakeModel("m1")], 1, n, dataset)["task_ids"]


def _ids(per_model):
    return sorted(next(iter(per_model.values())))


def _fake_run(task_ids, status="completed", scoring_version=SCORING_VERSION, dataset="main"):
    """A run with one result per task id, stored directly."""
    db.upsert_model("m1", "m1", "groq", "cloud")
    evaluator.sync_tasks()
    run_id = db.create_run(dataset=dataset, scoring_version=scoring_version)
    for tid in task_ids:
        db.insert_result(run_id, "m1", tid, 0, "ans", 5.0, 1.0)
    db.finish_run(run_id, status)
    return run_id


def test_coverage_counts_distinct_comparable_runs(env):
    _fake_run(["a0", "a1"])
    _fake_run(["a0"])
    assert db.get_task_coverage("main") == {"a0": 2, "a1": 1}
    assert db.count_comparable_runs("main") == 2


def test_least_covered_tasks_are_chosen_first(env):
    _fake_run(["a0", "a1", "a2", "b0"])
    _fake_run(["a0", "a1", "b1"])
    ids = _plan_ids(2)
    assert [t for t in ids if t.startswith("a")] == ["a3", "a4"]
    b_ids = [t for t in ids if t.startswith("b")]
    assert len(b_ids) == 2 and "b2" in b_ids  # b2 is unused, then one of the tied b0/b1


def test_consecutive_small_runs_cover_every_task(env):
    used: set[str] = set()
    for _ in range(3):  # ceil(5 / 2) runs cover category "a", 2 runs cover "b"
        _, per_model = _run(2)
        used.update(_ids(per_model))
    assert used == {t["id"] for t in DATASET}
    coverage = db.get_task_coverage("main")
    # Rotation keeps coverage even: no task is used twice before every task is used once.
    assert max(coverage.values()) - min(coverage.values()) <= 1


def test_plan_matches_the_run_and_ties_are_deterministic(env):
    _run(2)
    planned = _plan_ids(2)
    assert planned == _plan_ids(2)  # deterministic
    _, per_model = _run(2, models=("m1", "m2"))
    assert planned == sorted(per_model["m1"], key=lambda t: (t[0], t))
    assert per_model["m1"] == per_model["m2"]  # all models of a run get the same tasks


def test_ties_are_not_broken_by_id_order(env):
    # With no coverage at all, some salt must pick something other than the first ids.
    picks = set()
    for salt in range(10):
        chosen = evaluator._limit_tasks(DATASET, 2, {}, salt)
        picks.add(tuple(t["id"] for t in chosen if t["category"] == "a"))
    assert len(picks) > 1


def test_run_task_order_stays_sorted_by_category_and_id(env):
    _fake_run(["a0", "a1"])
    ids = _plan_ids(3)
    assert ids == sorted(ids, key=lambda t: (t[0], t))


def test_failed_and_old_version_runs_do_not_count_as_coverage(env):
    _fake_run(["a0", "a1", "a2"], status="failed")
    _fake_run(["a0", "a1", "a2"], scoring_version=SCORING_VERSION - 1)
    run_id = db.create_run(dataset="main")  # still running
    db.insert_result(run_id, "m1", "a3", 0, "ans", 5.0, 1.0)
    assert db.get_task_coverage("main") == {}
    assert db.count_comparable_runs("main") == 0


def test_only_the_current_datasets_coverage_matters(env):
    _fake_run(["o1"], dataset="other")
    assert db.get_task_coverage("main") == {}
    assert db.count_comparable_runs("main") == 0
    assert db.get_task_coverage("other") == {"o1": 1}
    assert _plan_ids(1, "other") == ["o2"]


def test_without_limit_every_task_is_used(env):
    _fake_run(["a0"])
    assert _plan_ids(None) == sorted(t["id"] for t in DATASET)
    _, per_model = _run(None)
    assert _ids(per_model) == sorted(t["id"] for t in DATASET)
