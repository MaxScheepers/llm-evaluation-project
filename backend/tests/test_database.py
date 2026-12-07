"""
Tests for database.py: schema, stored fields and leaderboard filtering.
Uses a temporary SQLite file, never the real eval.db.
"""


import sqlite3

import numpy as np
import pytest

import database as db
import leaderboard
from config import JUDGE_MODEL
from scoring import JUDGE_PROMPT_HASH


@pytest.fixture
def tmp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "eval.db")
    db.init_db()
    db.upsert_model("m1", "m1", "openrouter", "cloud")
    db.upsert_tasks([{"id": "t1", "category": "factual", "prompt": "p",
                      "reference_answer": "r", "scoring_method": "final_answer"}])
    # Completed, so that scope "all" (completed runs only) includes it.
    run_id = db.create_run()
    db.finish_run(run_id, "completed")
    return run_id


def _add(run_id, idx, score, latency, status="ok", model_id="m1"):
    db.insert_result(run_id, model_id, "t1", idx, "ans" if status != "error" else None,
                     score, latency, status=status)


def _run(reps, status="completed"):
    """Create a run with the given repetitions and finish it with `status`."""
    run_id = db.create_run(repetitions=reps)
    db.finish_run(run_id, status)
    return run_id


def _add_scores(run_id, scores, model_id="m1", latency=1000.0):
    for i, sc in enumerate(scores):
        _add(run_id, i, sc, latency, model_id=model_id)


def test_init_db_twice_is_safe(tmp_db):
    db.init_db()


def test_leaderboard_ignores_non_ok_rows(tmp_db):
    _add(tmp_db, 0, 4.0, 1000.0)
    _add(tmp_db, 1, 4.0, 1000.0)
    _add(tmp_db, 2, None, None, status="error")
    _add(tmp_db, 3, None, 900.0, status="judge_error")
    row = leaderboard.get_leaderboard()[0]
    assert row["quality_score"] == 4.0
    assert row["latency_ms"] == 1000.0
    assert row["n_valid"] == 2
    assert row["n_total"] == 4


def test_leaderboard_lists_model_without_ok_rows_without_scores(tmp_db):
    _add(tmp_db, 0, None, None, status="error")
    [row] = leaderboard.get_leaderboard()
    assert row["quality_score"] is None and row["ranked"] is False


def test_models_no_longer_configured_are_hidden_everywhere(tmp_db):
    db.upsert_model("old", "old", "ollama", "local")
    _add(tmp_db, 0, 4.0, 1000.0)
    _add(tmp_db, 1, 2.0, 1000.0, model_id="old")
    db.sync_models(["m1"])
    assert [r["model_id"] for r in leaderboard.get_leaderboard()] == ["m1"]
    assert [m["id"] for m in db.get_all_models()] == ["m1"]
    assert leaderboard.get_model_detail("old")["task_results"] == []
    assert db.get_task_stats()["t1"]["n_valid"] == 1
    # Running it again makes it current again.
    db.upsert_model("old", "old", "ollama", "local")
    assert {r["model_id"] for r in leaderboard.get_leaderboard()} == {"m1", "old"}


def test_a_hidden_model_does_not_narrow_the_shared_basis(tmp_db):
    db.upsert_tasks([{"id": f"t{i}", "category": "factual", "prompt": f"p{i}",
                      "reference_answer": "r", "scoring_method": "final_answer"} for i in range(1, 4)])
    db.upsert_model("old", "old", "ollama", "local")
    for task_id in ("t1", "t2", "t3"):
        db.insert_result(tmp_db, "m1", task_id, 0, "a", 5.0, 1.0)
    db.insert_result(tmp_db, "old", "t1", 0, "a", 5.0, 1.0)
    db.sync_models(["m1"])
    [row] = leaderboard.get_leaderboard()
    assert row["n_tasks_scored"] == 3 and row["shared_basis"] is True


def test_init_db_adds_the_active_flag_to_an_old_database(tmp_db):
    with db.get_connection() as conn:
        conn.execute("ALTER TABLE models DROP COLUMN active")
    db.init_db()
    assert [m["id"] for m in db.get_all_models()] == ["m1"]


def test_model_detail_scores_only_ok_but_lists_all(tmp_db):
    _add(tmp_db, 0, 4.0, 1000.0)
    _add(tmp_db, 1, None, None, status="error")
    detail = leaderboard.get_model_detail("m1")
    assert detail["category_scores"][0]["avg_score"] == 4.0
    assert {r["status"] for r in detail["task_results"]} == {"ok", "error"}


# ---------------------------------------------------------------------------
# runs.repetitions, scope and consistency
# ---------------------------------------------------------------------------

def test_create_run_stores_repetitions(tmp_db):
    run_id = db.create_run(repetitions=5)
    with db.get_connection() as c:
        assert c.execute("SELECT repetitions FROM runs WHERE id=?", (run_id,)).fetchone()[0] == 5


def test_scope_last_uses_only_latest_completed_run(tmp_db):
    old = _run(1)
    _add_scores(old, [1.0])
    new = _run(1)
    _add_scores(new, [5.0])
    _run(1, status="failed")  # newer but not completed: must be ignored
    assert leaderboard.get_leaderboard("last")[0]["quality_score"] == 5.0
    assert leaderboard.get_leaderboard("all")[0]["quality_score"] == 3.0


def test_scope_last_without_completed_run_is_empty(tmp_db):
    assert leaderboard.get_leaderboard("last") == []


def test_model_detail_respects_scope(tmp_db):
    old = _run(1)
    _add_scores(old, [1.0])
    new = _run(1)
    _add_scores(new, [5.0])
    last = leaderboard.get_model_detail("m1", "last")
    assert last["category_scores"][0]["avg_score"] == 5.0
    assert {r["run_id"] for r in last["task_results"]} == {new}
    assert leaderboard.get_model_detail("m1", "all")["category_scores"][0]["avg_score"] == 3.0


def test_unknown_scope_raises(tmp_db):
    with pytest.raises(ValueError):
        leaderboard.get_leaderboard("yesterday")


def test_consistency_is_none_below_three_reps(tmp_db):
    run = _run(2)
    _add_scores(run, [3.0, 5.0])
    row = leaderboard.get_leaderboard("last")[0]
    assert row["consistency_std"] is None
    assert row["n_consistency_tasks"] == 0


def test_quality_score_is_the_mean_task_score(tmp_db):
    run = _run(1)
    _add_scores(run, [4.0], latency=1000.0)
    row = leaderboard.get_leaderboard("last")[0]
    assert row["quality_score"] == pytest.approx(4.0, abs=1e-3)


def test_latency_does_not_affect_the_quality_score(tmp_db):
    db.upsert_model("m2", "m2", "ollama", "local")
    run = _run(1)
    _add_scores(run, [4.0], model_id="m1", latency=100.0)
    _add_scores(run, [4.0], model_id="m2", latency=90000.0)
    rows = {r["model_id"]: r for r in leaderboard.get_leaderboard("last")}
    assert rows["m1"]["quality_score"] == rows["m2"]["quality_score"]
    assert rows["m1"]["latency_ms"] == 100.0 and rows["m2"]["latency_ms"] == 90000.0


def test_consistency_computed_with_three_reps(tmp_db):
    run = _run(3)
    _add_scores(run, [3.0, 5.0, 4.0])
    row = leaderboard.get_leaderboard("last")[0]
    assert row["consistency_std"] == pytest.approx(0.8165, abs=1e-3)
    assert row["n_consistency_tasks"] == 1
    # Consistency is reported, not scored: it does not change the score
    assert row["quality_score"] == pytest.approx(4.0, abs=1e-3)


def test_task_with_single_valid_rep_is_skipped_for_consistency(tmp_db):
    run = _run(3)
    _add(run, 0, 4.0, 1000.0)
    _add(run, 1, None, None, status="error")
    _add(run, 2, None, None, status="error")
    assert leaderboard.get_leaderboard("last")[0]["consistency_std"] is None


def test_all_scope_ignores_runs_with_fewer_than_three_reps_for_consistency(tmp_db):
    short = _run(2)
    _add_scores(short, [1.0, 5.0])  # large spread, must not count
    long = _run(3)
    _add_scores(long, [4.0, 4.0, 4.0])
    row = leaderboard.get_leaderboard("all")[0]
    assert row["consistency_std"] == pytest.approx(0.0, abs=1e-6)
    assert row["n_consistency_tasks"] == 1


def test_consistency_is_reported_per_model_and_never_scored(tmp_db):
    db.upsert_model("m2", "m2", "openrouter", "cloud")
    long = _run(3)
    _add_scores(long, [3.0, 5.0, 4.0], model_id="m1")
    for i in range(3):  # m2 has no valid reps
        _add(long, i, None, None, status="error", model_id="m2")
    short = _run(1)
    _add_scores(short, [4.0], model_id="m2")
    rows = leaderboard.get_leaderboard("all")
    by_id = {r["model_id"]: r for r in rows}
    assert by_id["m1"]["consistency_std"] is not None
    assert by_id["m2"]["consistency_std"] is None
    assert all("consistency_in_score" not in r for r in rows)
    assert by_id["m1"]["quality_score"] == pytest.approx(4.0, abs=1e-3)


# ---------------------------------------------------------------------------
# Traceability: judge details, run settings, task hash
# ---------------------------------------------------------------------------

TASK_ROW = {"id": "t1", "category": "factual", "prompt": "p",
            "reference_answer": "r", "scoring_method": "final_answer"}


def test_create_run_stores_task_limit_and_judge_model(tmp_db):
    run_id = db.create_run(repetitions=3, tasks_per_category=4, judge_model="qwen2.5:7b")
    with db.get_connection() as c:
        row = c.execute("SELECT tasks_per_category, judge_model FROM runs WHERE id=?", (run_id,)).fetchone()
    assert (row["tasks_per_category"], row["judge_model"]) == (4, "qwen2.5:7b")


def test_run_without_limit_or_judge_stores_null(tmp_db):
    run_id = db.create_run(repetitions=1)
    with db.get_connection() as c:
        row = c.execute("SELECT tasks_per_category, judge_model FROM runs WHERE id=?", (run_id,)).fetchone()
    assert row["tasks_per_category"] is None and row["judge_model"] is None


def test_judge_details_round_trip_into_model_detail(tmp_db):
    db.insert_result(tmp_db, "m1", "t1", 0, "ans", 4.0, 10.0,
                     judge_reasoning="why", judge_model="jm", judge_raw="{}",
                     task_hash=db.task_hash(TASK_ROW))
    row = leaderboard.get_model_detail("m1")["task_results"][0]
    assert row["judge_reasoning"] == "why" and row["judge_model"] == "jm" and row["judge_raw"] == "{}"


def test_judge_error_row_keeps_the_raw_output(tmp_db):
    db.insert_result(tmp_db, "m1", "t1", 0, "ans", None, 10.0, status="judge_error",
                     error_message="JSONDecodeError", judge_model="jm", judge_raw="garbage")
    row = leaderboard.get_model_detail("m1")["task_results"][0]
    assert row["judge_raw"] == "garbage" and row["judge_model"] == "jm"


def test_task_hash_depends_on_prompt_reference_and_method():
    base = db.task_hash(TASK_ROW)
    assert db.task_hash(dict(TASK_ROW)) == base
    assert db.task_hash({**TASK_ROW, "prompt": "other"}) != base
    assert db.task_hash({**TASK_ROW, "reference_answer": "8|eight"}) != base
    assert db.task_hash({**TASK_ROW, "scoring_method": "label_match"}) != base
    assert db.task_hash({**TASK_ROW, "category": "other"}) == base  # category does not define the task


def test_task_changed_flag(tmp_db):
    db.insert_result(tmp_db, "m1", "t1", 0, "ans", 4.0, 10.0, task_hash=db.task_hash(TASK_ROW))
    assert leaderboard.get_model_detail("m1")["task_results"][0]["task_changed"] is False
    db.upsert_tasks([{**TASK_ROW, "reference_answer": "changed"}])
    assert leaderboard.get_model_detail("m1", tmp_db)["task_results"][0]["task_changed"] is True


def test_old_result_without_hash_is_not_flagged(tmp_db):
    db.insert_result(tmp_db, "m1", "t1", 0, "ans", 4.0, 10.0)
    db.upsert_tasks([{**TASK_ROW, "reference_answer": "changed"}])
    assert leaderboard.get_model_detail("m1")["task_results"][0]["task_changed"] is False


# ---------------------------------------------------------------------------
# Datasets, single-run scope, allrounder, run results
# ---------------------------------------------------------------------------

def _dataset_run(dataset, scores, reps=1, status="completed", model_id="m1", task_id="t1"):
    """A finished run of `dataset` with one result per score."""
    run_id = db.create_run(repetitions=reps, dataset=dataset)
    db.finish_run(run_id, status)
    for i, sc in enumerate(scores):
        db.insert_result(run_id, model_id, task_id, i, "ans", sc, 100.0)
    return run_id


def test_create_run_stores_the_dataset(tmp_db):
    run_id = db.create_run(dataset="hard")
    assert db.get_run(run_id)["dataset"] == "hard"


def test_upsert_tasks_defaults_the_dataset_and_keeps_a_given_one(tmp_db):
    db.upsert_tasks([{**TASK_ROW, "id": "t2", "dataset": "hard"}, {**TASK_ROW, "id": "t3"}])
    by_id = {t["id"]: t["dataset"] for t in db.get_all_tasks()}
    assert by_id["t2"] == "hard" and by_id["t3"] == db.DEFAULT_DATASET


def test_leaderboard_is_limited_to_one_dataset(tmp_db):
    db.upsert_tasks([{**TASK_ROW, "id": "h1", "dataset": "hard"}])
    _dataset_run("basic", [4.0])
    _dataset_run("hard", [2.0], task_id="h1")
    assert leaderboard.get_leaderboard("all", "basic")[0]["quality_score"] == 4.0
    assert leaderboard.get_leaderboard("all", "hard")[0]["quality_score"] == 2.0
    assert leaderboard.get_leaderboard("all", "nope") == []


def test_scope_last_is_the_latest_run_of_that_dataset(tmp_db):
    db.upsert_tasks([{**TASK_ROW, "id": "h1", "dataset": "hard"}])
    _dataset_run("basic", [4.0])
    _dataset_run("hard", [2.0], task_id="h1")  # newer overall, but another dataset
    assert leaderboard.get_leaderboard("last", "basic")[0]["quality_score"] == 4.0


def test_scope_run_id_selects_exactly_that_run(tmp_db):
    first = _dataset_run("basic", [2.0])
    _dataset_run("basic", [4.0])
    assert leaderboard.get_leaderboard(first, "basic")[0]["quality_score"] == 2.0
    assert leaderboard.get_model_detail("m1", first)["category_scores"][0]["avg_score"] == 2.0


def test_scope_run_id_works_for_a_failed_run(tmp_db):
    run_id = _dataset_run("basic", [3.0], status="failed")
    assert leaderboard.get_leaderboard(run_id, "basic")[0]["quality_score"] == 3.0


def test_bool_is_not_a_run_id(tmp_db):
    with pytest.raises(ValueError):
        leaderboard.get_leaderboard(True)  # type: ignore[arg-type]


def test_allrounder_weights_datasets_equally(tmp_db):
    db.upsert_tasks([{**TASK_ROW, "id": "h1", "dataset": "hard"}])
    # basic has three results (avg 5.0), hard has one (2.0). Pooled would give 4.25.
    _dataset_run("basic", [5.0, 5.0, 5.0])
    _dataset_run("hard", [2.0], task_id="h1")
    row = leaderboard.get_allrounder()[0]
    assert row["quality_score"] == pytest.approx(3.5)  # (5.0 + 2.0) / 2
    assert row["quality_score"] == pytest.approx(3.5)
    assert (row["n_datasets"], row["n_datasets_total"]) == (2, 2)


def test_last_run_leaderboard_is_only_the_newest_run_of_any_dataset(tmp_db):
    db.upsert_tasks([{**TASK_ROW, "id": "h1", "dataset": "hard"}])
    _dataset_run("basic", [1.0])
    _dataset_run("hard", [3.0], task_id="h1")
    newest = _dataset_run("basic", [5.0])
    row = leaderboard.get_last_run_leaderboard()[0]
    assert (row["quality_score"], row["n_total"]) == (5.0, 1)
    assert leaderboard.get_last_run_leaderboard() == leaderboard.get_leaderboard(newest, "basic")
    detail = leaderboard.get_model_detail("m1", "last")
    assert [r["run_id"] for r in detail["task_results"]] == [newest]


def test_last_run_leaderboard_skips_unfinished_runs(tmp_db):
    db.upsert_tasks([{**TASK_ROW, "id": "h1", "dataset": "hard"}])
    _dataset_run("hard", [3.0], task_id="h1")
    _dataset_run("basic", [5.0], status="failed")
    _dataset_run("basic", [1.0], status="running")
    assert leaderboard.get_last_run_leaderboard()[0]["quality_score"] == 3.0


def test_last_run_leaderboard_is_empty_without_a_comparable_run(tmp_db):
    assert leaderboard.get_last_run_leaderboard() == []


def test_allrounder_consistency_needs_every_dataset(tmp_db):
    db.upsert_tasks([{**TASK_ROW, "id": "h1", "dataset": "hard"}])
    _dataset_run("basic", [4.0, 5.0, 3.0], reps=3)  # has consistency
    _dataset_run("hard", [2.0], reps=1, task_id="h1")  # has none
    row = leaderboard.get_allrounder()[0]
    assert row["consistency_std"] is None


def test_allrounder_is_empty_without_results(tmp_db):
    assert leaderboard.get_allrounder() == []


def test_model_detail_can_be_limited_to_a_dataset(tmp_db):
    db.upsert_tasks([{**TASK_ROW, "id": "h1", "dataset": "hard"}])
    _dataset_run("basic", [4.0])
    _dataset_run("hard", [2.0], task_id="h1")
    ids = {r["task_id"] for r in leaderboard.get_model_detail("m1", "all", "hard")["task_results"]}
    assert ids == {"h1"}


def test_run_results_list_every_result_with_model_task_and_judge_data(tmp_db):
    db.insert_result(tmp_db, "m1", "t1", 0, "the answer", 4.0, 10.0,
                     judge_reasoning="because", judge_model="jm", judge_raw="{}")
    db.insert_result(tmp_db, "m1", "t1", 1, None, None, None, status="error", error_message="boom")
    results = db.get_run_results(tmp_db)
    assert [r["run_index"] for r in results] == [0, 1]
    first = results[0]
    assert first["model_name"] == "m1" and first["model_type"] == "cloud"
    assert first["prompt"] == "p" and first["reference_answer"] == "r" and first["category"] == "factual"
    assert first["model_answer"] == "the answer" and first["judge_reasoning"] == "because"
    assert results[1]["status"] == "error" and results[1]["error_message"] == "boom"
    assert "scoring_method" not in first


def test_run_results_of_another_run_are_not_included(tmp_db):
    other = _dataset_run("basic", [3.0])
    db.insert_result(tmp_db, "m1", "t1", 0, "a", 4.0, 1.0)
    assert [r["quality_score"] for r in db.get_run_results(other)] == [3.0]


def test_get_run_unknown_is_none(tmp_db):
    assert db.get_run(999) is None


def test_task_stats_count_only_ok_results(tmp_db):
    db.insert_result(tmp_db, "m1", "t1", 0, "a", 4.0, 1.0)
    db.insert_result(tmp_db, "m1", "t1", 1, "a", 2.0, 1.0)
    db.insert_result(tmp_db, "m1", "t1", 2, None, None, None, status="error")
    stats = db.get_task_stats()["t1"]
    assert stats["n_valid"] == 2 and stats["avg_score"] == 3.0


def test_create_run_stores_the_judge_prompt_hash(tmp_db):
    run_id = db.create_run(judge_model="jm", judge_prompt_hash="abc123")
    assert db.get_run(run_id)["judge_prompt_hash"] == "abc123"
    assert db.get_run(db.create_run())["judge_prompt_hash"] is None


# ---------------------------------------------------------------------------
# Scope "all": completed runs only
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("status", ["failed", "running"])
def test_scope_all_ignores_unfinished_runs(tmp_db, status):
    _add(tmp_db, 0, 4.0, 100.0)
    half = db.create_run()
    if status != "running":
        db.finish_run(half, status)
    _add(half, 0, 0.0, 100.0)
    assert leaderboard.get_leaderboard("all")[0]["quality_score"] == 4.0


def test_a_failed_run_can_still_be_inspected_by_id(tmp_db):
    failed = db.create_run()
    db.finish_run(failed, "failed")
    _add(failed, 0, 2.0, 100.0)
    assert leaderboard.get_leaderboard(failed)[0]["quality_score"] == 2.0


# ---------------------------------------------------------------------------
# Ranked flag: too many failed results keep a model out of the ranking
# ---------------------------------------------------------------------------

def test_model_with_enough_valid_results_is_ranked(tmp_db):
    for i in range(9):
        _add(tmp_db, i, 3.0, 100.0)
    _add(tmp_db, 9, None, None, status="error")  # 9 of 10 valid = MIN_VALID_SHARE
    assert leaderboard.get_leaderboard()[0]["ranked"] is True


def test_model_without_any_valid_result_is_listed_unranked(tmp_db):
    db.upsert_model("m2", "m2", "openrouter", "cloud")
    _add(tmp_db, 0, 3.0, 100.0)
    _add(tmp_db, 0, None, None, status="error", model_id="m2")
    rows = leaderboard.get_leaderboard()
    assert [r["model_id"] for r in rows] == ["m1", "m2"]
    broken = rows[1]
    assert broken["ranked"] is False
    assert broken["quality_score"] is None and broken["quality_score"] is None
    assert (broken["n_valid"], broken["n_total"]) == (0, 1)


def test_a_few_judge_errors_do_not_cost_the_model_its_rank(tmp_db):
    # The judge failed on 1 of 10 answers (= MAX_JUDGE_ERROR_SHARE); the model answered all.
    for i in range(9):
        _add(tmp_db, i, 4.0, 100.0)
    _add(tmp_db, 9, None, 100.0, status="judge_error")
    row = leaderboard.get_leaderboard()[0]
    assert row["ranked"] is True
    assert row["n_judge_error"] == 1


def test_too_many_judge_errors_cost_the_rank(tmp_db):
    # 2 of 10 left out: the score would rest on the easy-to-grade answers.
    for i in range(8):
        _add(tmp_db, i, 4.0, 100.0)
    _add(tmp_db, 8, None, 100.0, status="judge_error")
    _add(tmp_db, 9, None, 100.0, status="judge_error")
    row = leaderboard.get_leaderboard()[0]
    assert row["ranked"] is False and row["quality_score"] == 4.0


def test_model_with_many_failures_is_listed_but_not_ranked_and_sorted_last(tmp_db):
    db.upsert_model("m2", "m2", "openrouter", "cloud")
    _add(tmp_db, 0, 5.0, 100.0)                       # m1: one valid, high score...
    _add(tmp_db, 1, None, None, status="error")       # ...but half its results failed
    _add(tmp_db, 0, 2.0, 100.0, model_id="m2")        # m2: lower score, all valid
    rows = leaderboard.get_leaderboard()
    assert [r["model_id"] for r in rows] == ["m2", "m1"]
    assert [r["ranked"] for r in rows] == [True, False]


# ---------------------------------------------------------------------------
# Allrounder: one formula for the whole table
# ---------------------------------------------------------------------------

def test_allrounder_consistency_needs_every_dataset_and_is_not_scored(tmp_db):
    db.upsert_tasks([{**TASK_ROW, "id": "h1", "dataset": "hard"}])
    _dataset_run("basic", [4.0, 4.0, 4.0], reps=3)
    _dataset_run("hard", [2.0], task_id="h1")
    row = leaderboard.get_allrounder()[0]
    assert row["consistency_std"] is None  # hard has none
    assert row["quality_score"] == pytest.approx(3.0)


def test_allrounder_quality_score_ignores_consistency(tmp_db):
    db.upsert_tasks([{**TASK_ROW, "id": "h1", "dataset": "hard"}])
    _dataset_run("basic", [4.0, 4.0, 4.0], reps=3)          # std 0
    _dataset_run("hard", [2.0, 2.0, 2.0], reps=3, task_id="h1")  # std 0
    row = leaderboard.get_allrounder()[0]
    assert row["consistency_std"] == pytest.approx(0.0)
    assert row["quality_score"] == pytest.approx(3.0)


def test_allrounder_model_missing_a_dataset_is_not_ranked(tmp_db):
    db.upsert_model("m2", "m2", "openrouter", "cloud")
    db.upsert_tasks([{**TASK_ROW, "id": "h1", "dataset": "hard"}])
    _dataset_run("basic", [5.0])                              # m1: basic only
    _dataset_run("basic", [3.0], model_id="m2")               # m2: both datasets
    _dataset_run("hard", [3.0], task_id="h1", model_id="m2")
    rows = leaderboard.get_allrounder()
    assert [(r["model_id"], r["ranked"]) for r in rows] == [("m2", True), ("m1", False)]


# ---------------------------------------------------------------------------
# Run metadata: generation settings and scoring version
# ---------------------------------------------------------------------------

def test_run_stores_generation_config_and_scoring_version(tmp_db):
    run_id = db.create_run(generation_config={"temperature": 0.0, "seed": 42}, scoring_version=2)
    run = db.get_run(run_id)
    assert run["generation_config"] == {"temperature": 0.0, "seed": 42}
    assert run["scoring_version"] == 2
    listed = next(r for r in db.list_runs() if r["id"] == run_id)
    assert listed["generation_config"] == {"temperature": 0.0, "seed": 42}


def test_new_run_gets_the_current_scoring_version(tmp_db):
    run = db.get_run(db.create_run())
    assert run["generation_config"] is None
    assert run["scoring_version"] == db.SCORING_VERSION


def test_list_runs_is_newest_first(tmp_db):
    newer = db.create_run()
    assert [r["id"] for r in db.list_runs()][:2] == [newer, tmp_db]


# ---------------------------------------------------------------------------
# Scoring versions: scores of different formulas are never mixed
# ---------------------------------------------------------------------------

def _old_version_run(score):
    """A completed run as an older version of the code would have left it (no version)."""
    run_id = db.create_run()
    db.finish_run(run_id, "completed")
    with db.get_connection() as conn:
        conn.execute("UPDATE runs SET scoring_version = NULL WHERE id = ?", (run_id,))
    _add(run_id, 0, score, 100.0)
    return run_id


def test_scope_all_ignores_runs_of_an_older_scoring_version(tmp_db):
    _add(tmp_db, 0, 4.0, 100.0)
    _old_version_run(1.0)
    assert leaderboard.get_leaderboard("all")[0]["quality_score"] == 4.0


def test_scope_last_skips_a_newer_run_of_an_older_scoring_version(tmp_db):
    _add(tmp_db, 0, 4.0, 100.0)
    _old_version_run(1.0)  # newer id, but old formulas
    assert leaderboard.get_leaderboard("last", db.DEFAULT_DATASET)[0]["quality_score"] == 4.0


def test_an_old_version_run_can_still_be_inspected_by_id(tmp_db):
    old = _old_version_run(1.0)
    assert leaderboard.get_leaderboard(old)[0]["quality_score"] == 1.0


def test_task_stats_count_only_comparable_runs(tmp_db):
    _add(tmp_db, 0, 4.0, 100.0)
    _old_version_run(1.0)
    failed = db.create_run()
    db.finish_run(failed, "failed")
    _add(failed, 0, 0.0, 100.0)
    assert db.get_task_stats()["t1"] == {"n_valid": 1, "avg_score": 4.0}


# ---------------------------------------------------------------------------
# Uncertainty: intervals and ranks
# ---------------------------------------------------------------------------

def _tasks(dataset, n, prefix=None):
    """n tasks of `dataset` in two equally sized categories. Returns their ids."""
    prefix = prefix or dataset
    ids = [f"{prefix}{i}" for i in range(n)]
    db.upsert_tasks([{**TASK_ROW, "id": t, "category": ("a", "b")[i % 2], "dataset": dataset}
                     for i, t in enumerate(ids)])
    return ids


def _scored_run(dataset, scores_by_model, task_ids):
    """A completed run of `dataset`; scores_by_model maps model id -> one score per task."""
    run_id = db.create_run(dataset=dataset)
    db.finish_run(run_id, "completed")
    for model_id, scores in scores_by_model.items():
        db.upsert_model(model_id, model_id, "openrouter", "cloud")
        for task_id, sc in zip(task_ids, scores):
            db.insert_result(run_id, model_id, task_id, 0, "ans", sc, 100.0)
    return run_id


def _varied(n, offset=0.0):
    return [min(5.0, 1.0 + (i % 4) * 0.5 + offset) for i in range(n)]


def test_leaderboard_rows_carry_the_uncertainty_fields(tmp_db):
    ids = _tasks("basic", 12)
    _scored_run("basic", {"m1": _varied(12)}, ids)
    [row] = leaderboard.get_leaderboard("all", "basic")
    assert row["n_tasks"] == 12
    assert row["ci_low"] <= row["quality_score"] <= row["ci_high"]
    assert row["rank"] == 1
    assert "_samples" not in row


def test_no_interval_below_ten_tasks(tmp_db):
    ids = _tasks("basic", 9)
    _scored_run("basic", {"m1": _varied(9)}, ids)
    [row] = leaderboard.get_leaderboard("all", "basic")
    assert (row["n_tasks"], row["ci_low"], row["ci_high"]) == (9, None, None)


def test_equal_models_share_a_rank_and_a_better_one_ranks_above(tmp_db):
    ids = _tasks("basic", 20)
    _scored_run("basic", {"m1": _varied(20), "m2": _varied(20), "m3": _varied(20, 2.0)}, ids)
    ranks = {r["model_id"]: r["rank"] for r in leaderboard.get_leaderboard("all", "basic")}
    assert ranks == {"m3": 1, "m1": 2, "m2": 2}


def test_repetitions_are_averaged_per_task_before_resampling(tmp_db):
    ids = _tasks("basic", 10)
    run_id = _scored_run("basic", {"m1": _varied(10)}, ids)
    for task_id in ids:  # a second repetition of every task
        db.insert_result(run_id, "m1", task_id, 1, "ans", 5.0, 100.0)
    [row] = leaderboard.get_leaderboard("all", "basic")
    assert row["n_tasks"] == 10 and row["ci_low"] is not None


def test_allrounder_has_interval_and_rank_with_enough_tasks_everywhere(tmp_db):
    basic, hard = _tasks("basic", 10), _tasks("hard", 10, "h")
    _scored_run("basic", {"m1": _varied(10), "m2": _varied(10, 2.0)}, basic)
    _scored_run("hard", {"m1": _varied(10), "m2": _varied(10, 2.0)}, hard)
    rows = {r["model_id"]: r for r in leaderboard.get_allrounder()}
    assert rows["m2"]["rank"] == 1 and rows["m1"]["rank"] == 2
    for r in rows.values():
        assert r["ci_low"] <= r["quality_score"] <= r["ci_high"]
        assert r["n_tasks"] == 20
        assert "_samples" not in r


def test_allrounder_without_enough_tasks_in_a_dataset_has_no_interval_or_rank(tmp_db):
    basic, hard = _tasks("basic", 10), _tasks("hard", 4, "h")
    _scored_run("basic", {"m1": _varied(10)}, basic)
    _scored_run("hard", {"m1": _varied(4)}, hard)
    [row] = leaderboard.get_allrounder()
    assert (row["ci_low"], row["ci_high"], row["rank"]) == (None, None, None)
    assert row["ranked"] is True


def test_allrounder_samples_are_the_equal_weight_average_per_resample():
    a, b = np.array([1.0, 2.0, 3.0]), np.array([3.0, 4.0, 5.0])
    rows = [{"_samples": a}, {"_samples": b}]
    assert leaderboard._allrounder_samples(rows, 2).tolist() == [2.0, 3.0, 4.0]
    assert leaderboard._allrounder_samples(rows[:1], 2) is None  # a dataset is missing
    assert leaderboard._allrounder_samples([{"_samples": a}, {"_samples": None}], 2) is None


def test_allrounder_ranks_a_perfect_pass_fail_model(tmp_db):
    basic, hard = _tasks("basic", 10), _tasks("hard", 10, "h")
    _scored_run("basic", {"m1": _varied(10), "m2": [5.0] * 10}, basic)
    _scored_run("hard", {"m1": _varied(10), "m2": [5.0] * 10}, hard)
    rows = {r["model_id"]: r for r in leaderboard.get_allrounder()}
    assert rows["m2"]["rank"] == 1 and rows["m2"]["ci_low"] is not None
    assert rows["m1"]["rank"] == 2


def test_runs_say_whether_they_are_comparable(tmp_db):
    old = _old_version_run(1.0)
    failed = db.create_run()
    db.finish_run(failed, "failed")
    running = db.create_run()
    flags = {r["id"]: r["comparable"] for r in db.list_runs()}
    assert flags == {tmp_db: True, old: False, failed: False, running: False}
    assert db.get_run(tmp_db)["comparable"] is True


def test_score_details_are_returned_unpacked(tmp_db):
    task = {"id": "c1", "category": "code", "prompt": "p", "reference_answer": "r",
            "scoring_method": "unit_tests", "tests": ["assert a", "assert b"]}
    db.upsert_tasks([task])
    db.upsert_model("m1", "m1", "ollama", "local")
    run_id = db.create_run(dataset="basic")
    cases = [{"test": "assert a", "passed": True, "error": None},
             {"test": "assert b", "passed": False, "error": "AssertionError"}]
    db.insert_result(run_id, "m1", "c1", 0, "a", 2.5, 1.0, task_hash=db.task_hash(task),
                     score_details={"note": "1/2 tests passed", "failure_type": None, "unit_tests": cases})
    db.insert_result(run_id, "m1", "t1", 0, "a", 4.0, 1.0)
    db.finish_run(run_id, "completed")

    by_task = {r["task_id"]: r for r in db.get_run_results(run_id)}
    assert (by_task["t1"]["score_note"], by_task["t1"]["failure_type"], by_task["t1"]["unit_tests"]) == (None,) * 3
    assert by_task["c1"]["score_note"] == "1/2 tests passed" and by_task["c1"]["unit_tests"] == cases
    assert "tests" not in by_task["c1"] and "score_details" not in by_task["c1"]

    # The stored cases name the tests that ran, so they stay valid after an edit.
    db.upsert_tasks([{**task, "tests": ["assert a", "assert c"]}])
    detail = leaderboard.get_model_detail("m1", run_id)  # "all" no longer counts it
    changed = next(r for r in detail["task_results"] if r["task_id"] == "c1")
    assert changed["task_changed"] is True and changed["unit_tests"] == cases


def test_init_db_adds_missing_columns_to_an_old_database(tmp_db):
    with db.get_connection() as conn:
        conn.execute("ALTER TABLE results DROP COLUMN score_details")
    db.init_db()
    db.insert_result(tmp_db, "m1", "t1", 0, "a", 0.0, 1.0, score_details={"note": "n"})
    assert db.get_run_results(tmp_db)[0]["score_note"] == "n"


def test_connection_rolls_back_and_closes_when_the_block_raises(tmp_db):
    with pytest.raises(RuntimeError):
        with db.get_connection() as conn:
            conn.execute("DELETE FROM models")
            raise RuntimeError("boom")
    assert db.get_all_models()
    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT 1")


# ---------------------------------------------------------------------------
# Which results "all" and "last" count
# ---------------------------------------------------------------------------

JUDGED = {"id": "j1", "category": "summary", "prompt": "p", "reference_answer": "r",
          "scoring_method": "llm_judge", "must": ["x"]}


def _result(run_id, task, score):
    db.insert_result(run_id, "m1", task["id"], 0, "a", score, 1.0, task_hash=db.task_hash(task))


def _judged_run(model=None, prompt_hash=None):
    run_id = db.create_run(judge_model=model or JUDGE_MODEL, judge_prompt_hash=prompt_hash or JUDGE_PROMPT_HASH)
    db.finish_run(run_id, "completed")
    return run_id


def test_results_of_an_edited_task_count_only_in_the_single_run(tmp_db):
    _result(tmp_db, TASK_ROW, 4.0)
    db.upsert_tasks([{**TASK_ROW, "prompt": "edited"}])
    assert leaderboard.get_leaderboard("all") == []
    assert leaderboard.get_leaderboard("last") == []
    assert leaderboard.get_leaderboard(tmp_db)[0]["quality_score"] == 4.0
    assert db.get_task_stats() == {}
    assert db.get_task_coverage("basic") == {}  # the edited task is untested again
    assert leaderboard.get_excluded_results("all") == {"task_changed": 1, "judge_changed": 0}
    assert leaderboard.get_excluded_results(tmp_db) == {"task_changed": 0, "judge_changed": 0}


def test_results_of_a_removed_task_are_not_counted(tmp_db):
    _result(tmp_db, TASK_ROW, 4.0)
    db.upsert_tasks([JUDGED], retire_others=True)
    assert leaderboard.get_leaderboard("all") == []
    assert leaderboard.get_allrounder() == []
    assert leaderboard.get_excluded_results("all") == {"task_changed": 1, "judge_changed": 0}
    # A task that comes back unchanged counts again.
    db.upsert_tasks([TASK_ROW, JUDGED], retire_others=True)
    assert leaderboard.get_leaderboard("all")[0]["quality_score"] == 4.0


@pytest.mark.parametrize("model, prompt_hash", [("other-judge", None), (None, "other-prompt")])
def test_judged_results_need_the_current_judge(tmp_db, model, prompt_hash):
    db.upsert_tasks([JUDGED])
    current, other = _judged_run(), _judged_run(model, prompt_hash)
    _result(current, JUDGED, 5.0)
    _result(other, JUDGED, 1.0)
    unit = {**TASK_ROW, "id": "u1", "scoring_method": "unit_tests", "tests": ["assert True"]}
    db.upsert_tasks([unit])
    _result(other, unit, 3.0)  # no judge involved: the judge does not matter
    _result(other, TASK_ROW, 1.0)  # a rule task: the other judge read its badly formatted answers
    [row] = leaderboard.get_leaderboard("all")
    assert (row["n_total"], row["quality_score"]) == (2, 4.0)
    assert db.get_task_stats()["j1"] == {"n_valid": 1, "avg_score": 5.0}
    assert db.get_task_coverage("basic") == {"j1": 1, "u1": 1}
    assert leaderboard.get_excluded_results("all") == {"task_changed": 0, "judge_changed": 2}


def test_latency_is_the_median_over_tasks_of_the_mean_per_task(tmp_db):
    ids = _tasks("basic", 3)
    run_id = _scored_run("basic", {}, ids)
    # Task means: 200, 400 and 9000. The outlier does not move the median.
    for task_id, latencies in zip(ids, ([100.0, 300.0], [400.0], [9000.0])):
        for repetition, latency in enumerate(latencies):
            db.insert_result(run_id, "m1", task_id, repetition, "a", 5.0, latency)
    assert leaderboard.get_leaderboard("all", "basic")[0]["latency_ms"] == 400.0


# ---------------------------------------------------------------------------
# Category balance, shared basis, format rate, cost
# ---------------------------------------------------------------------------

def _insert(model_id, task_id, score, run_id, **kw):
    db.upsert_model(model_id, model_id, kw.pop("provider", "openrouter"), kw.pop("type", "cloud"))
    db.insert_result(run_id, model_id, task_id, 0, "ans", score, 100.0, **kw)


def _categorised(**categories):
    """Tasks {id: category}."""
    db.upsert_tasks([{**TASK_ROW, "id": t, "category": c} for t, c in categories.items()])


def test_every_category_counts_the_same(tmp_db):
    _categorised(a1="a", a2="a", a3="a", b1="b")
    run = _run(1)
    for task_id, score in [("a1", 5.0), ("a2", 5.0), ("a3", 5.0), ("b1", 1.0)]:
        _insert("m1", task_id, score, run)
    assert leaderboard.get_leaderboard("all")[0]["quality_score"] == 3.0  # not 4.0


def test_model_detail_averages_each_task_first(tmp_db):
    _categorised(a1="a", a2="a")
    first, second = _run(1), _run(1)
    _insert("m1", "a1", 5.0, first)
    _insert("m1", "a1", 5.0, second)
    _insert("m1", "a2", 2.0, first)
    assert leaderboard.get_model_detail("m1")["category_scores"] == [{"category": "a", "avg_score": 3.5}]


def test_ranked_models_are_scored_on_the_tasks_they_all_have(tmp_db):
    ids = _tasks("basic", 20)
    run = _scored_run("basic", {"m1": [4.0] * 18 + [1.0, 1.0]}, ids)
    for task_id in ids[:18]:
        _insert("m2", task_id, 4.0, run)
    for task_id in ids[18:]:
        _insert("m2", task_id, None, run, status="error")
    rows = {r["model_id"]: r for r in leaderboard.get_leaderboard("all", "basic")}
    assert rows["m1"]["quality_score"] == rows["m2"]["quality_score"] == 4.0
    assert (rows["m1"]["n_tasks"], rows["m2"]["n_tasks"]) == (20, 18)
    assert all(r["n_tasks_scored"] == 18 and r["n_tasks_board"] == 20 and r["shared_basis"] for r in rows.values())
    assert rows["m1"]["rank"] == rows["m2"]["rank"] == 1


def test_models_without_a_common_task_are_marked_and_not_ranked(tmp_db):
    _categorised(a1="a", a2="a")
    run = _run(1)
    _insert("m1", "a1", 5.0, run)
    _insert("m2", "a2", 1.0, run)
    rows = leaderboard.get_leaderboard("all")
    assert [(r["quality_score"], r["shared_basis"], r["rank"]) for r in rows] == [(5.0, False, None), (1.0, False, None)]


def test_format_rate_counts_rule_scored_answers_in_the_right_format(tmp_db):
    _categorised(a1="a", a2="a", a3="a", a4="a")
    run = _run(1)
    for task_id, score, failure in [("a1", 5.0, None), ("a2", 0.0, "wrong_value"),
                                    ("a3", 3.0, "extra_text"), ("a4", 0.0, "missing_line")]:
        _insert("m1", task_id, score, run, score_details={"failure_type": failure} if failure else None)
    assert leaderboard.get_leaderboard("all")[0]["format_rate"] == 0.5


def test_an_empty_answer_misses_the_format_and_counts_as_zero(tmp_db):
    _categorised(a1="a", a2="a")
    run = _run(1)
    _insert("m1", "a1", 5.0, run)
    _insert("m1", "a2", 0.0, run, score_details={"failure_type": "empty_answer"})
    [row] = leaderboard.get_leaderboard("all")
    assert row["format_rate"] == 0.5 and row["quality_score"] == 2.5


def test_unit_test_tasks_have_no_format_rate(tmp_db):
    db.upsert_tasks([{**TASK_ROW, "id": "u1", "scoring_method": "unit_tests", "tests": ["assert True"]}])
    run = _run(1)
    _insert("m1", "u1", 5.0, run)
    assert leaderboard.get_leaderboard("all")[0]["format_rate"] is None


def test_cost_per_1000_tasks_for_cloud_models_only(tmp_db):
    _categorised(a1="a", a2="a")
    run = _run(1)
    for task_id, cost in [("a1", 0.001), ("a2", 0.003)]:
        _insert("m1", task_id, 5.0, run, cost_usd=cost, judge_cost_usd=9.0)  # judge cost is not the model's
        _insert("local", task_id, 5.0, run, provider="ollama", type="local", prompt_tokens=5)
    rows = {r["model_id"]: r for r in leaderboard.get_leaderboard("all")}
    assert rows["m1"]["cost_per_1000_usd"] == pytest.approx(2.0)
    assert rows["local"]["cost_per_1000_usd"] is None


def test_cost_is_unknown_if_a_scored_task_has_none(tmp_db):
    _categorised(a1="a", a2="a")
    run = _run(1)
    _insert("m1", "a1", 5.0, run, cost_usd=0.001)
    _insert("m1", "a2", 5.0, run)
    assert leaderboard.get_leaderboard("all")[0]["cost_per_1000_usd"] is None


def test_tokens_and_costs_come_back_with_the_result(tmp_db):
    db.insert_result(tmp_db, "m1", "t1", 0, "ans", 4.0, 10.0, prompt_tokens=11, completion_tokens=7,
                     cost_usd=0.5, judge_cost_usd=0.25)
    [row] = db.get_run_results(tmp_db)
    assert (row["prompt_tokens"], row["completion_tokens"], row["cost_usd"], row["judge_cost_usd"]) == (11, 7, 0.5, 0.25)
    assert row["quality_score"] == 4.0


def test_leaderboard_breakdown_is_per_category_and_allrounder_per_dataset(tmp_db):
    db.upsert_tasks([{**TASK_ROW, "id": "h1", "dataset": "hard"}])
    _dataset_run("basic", [4.0])
    _dataset_run("hard", [2.0], task_id="h1")
    [row] = leaderboard.get_leaderboard("all", "basic")
    assert row["breakdown"] == {TASK_ROW["category"]: 4.0}
    assert leaderboard.get_allrounder()[0]["breakdown"] == {"basic": 4.0, "hard": 2.0}
