"""
Tests for database.py: status migration and leaderboard filtering.
Uses a temporary SQLite file, never the real eval.db.
"""

import sqlite3

import pytest

import database as db


@pytest.fixture
def tmp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "eval.db")
    db.init_db()
    db.upsert_model("m1", "m1", "groq", "cloud")
    db.upsert_tasks([{"id": "t1", "category": "factual", "prompt": "p",
                      "reference_answer": "r", "scoring_method": "llm_judge"}])
    return db.create_run()


def _add(run_id, idx, score, latency, status="ok"):
    db.insert_result(run_id, "m1", "t1", idx, "ans" if status != "error" else None,
                     score, latency, 0.0, status=status)


def test_migration_adds_status_to_old_table(tmp_path, monkeypatch):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute("""CREATE TABLE results (id INTEGER PRIMARY KEY, run_id INT, model_id TEXT,
        task_id TEXT, run_index INT, model_answer TEXT, correctness_score REAL,
        latency_ms REAL, cost_per_query REAL, scored_at TEXT)""")
    conn.execute("INSERT INTO results (run_id, model_id, task_id, run_index) VALUES (1,'m','t',0)")
    conn.commit()
    conn.close()
    monkeypatch.setattr(db, "DB_PATH", path)
    db.init_db()
    with db.get_connection() as c:
        assert c.execute("SELECT status FROM results").fetchone()["status"] == "ok"


def test_init_db_twice_is_safe(tmp_db):
    db.init_db()


def test_leaderboard_ignores_non_ok_rows(tmp_db):
    _add(tmp_db, 0, 4.0, 1000.0)
    _add(tmp_db, 1, 4.0, 1000.0)
    _add(tmp_db, 2, None, None, status="error")
    _add(tmp_db, 3, None, 900.0, status="judge_error")
    row = db.get_leaderboard()[0]
    assert row["correctness"] == 4.0
    assert row["latency_ms"] == 1000.0
    assert row["n_valid"] == 2
    assert row["n_total"] == 4


def test_leaderboard_omits_model_without_ok_rows(tmp_db):
    _add(tmp_db, 0, None, None, status="error")
    assert db.get_leaderboard() == []


def test_model_detail_scores_only_ok_but_lists_all(tmp_db):
    _add(tmp_db, 0, 4.0, 1000.0)
    _add(tmp_db, 1, None, None, status="error")
    detail = db.get_model_detail("m1")
    assert detail["category_scores"][0]["avg_score"] == 4.0
    assert {r["status"] for r in detail["task_results"]} == {"ok", "error"}
