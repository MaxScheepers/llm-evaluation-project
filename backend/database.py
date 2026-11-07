"""
SQLite database setup and query functions for the LLM Evaluation Framework.
Schema: models, tasks, runs (evaluation sessions), and results (per-task scores).
"""

import sqlite3
from pathlib import Path
from typing import Any

# In the container __file__ is /app/database.py, so this resolves to /app/results/eval.db,
# which matches the compose volume ./results:/app/results.
DB_PATH = Path(__file__).parent / "results" / "eval.db"


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db() -> None:
    """Create all tables if they don't exist."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with get_connection() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS models (
                id          TEXT PRIMARY KEY,
                name        TEXT NOT NULL,
                provider    TEXT NOT NULL,  -- 'ollama' | 'groq'
                type        TEXT NOT NULL,  -- 'local' | 'cloud'
                created_at  TEXT DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS tasks (
                id               TEXT PRIMARY KEY,
                category         TEXT NOT NULL,  -- 'factual' | 'reasoning' | 'code' | 'summarization'
                prompt           TEXT NOT NULL,
                reference_answer TEXT NOT NULL,
                scoring_method   TEXT NOT NULL   -- 'exact_match' | 'embedding_similarity' | 'llm_judge'
            );

            CREATE TABLE IF NOT EXISTS runs (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                started_at  TEXT DEFAULT (datetime('now')),
                finished_at TEXT,
                status      TEXT DEFAULT 'running'  -- 'running' | 'completed' | 'failed'
            );

            CREATE TABLE IF NOT EXISTS results (
                id                 INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id             INTEGER NOT NULL REFERENCES runs(id),
                model_id           TEXT NOT NULL REFERENCES models(id),
                task_id            TEXT NOT NULL REFERENCES tasks(id),
                run_index          INTEGER NOT NULL,  -- 0, 1, 2 for three repetitions
                model_answer       TEXT,
                correctness_score  REAL,
                latency_ms         REAL,
                cost_per_query     REAL DEFAULT 0.0,
                scored_at          TEXT DEFAULT (datetime('now')),
                status             TEXT NOT NULL DEFAULT 'ok',  -- 'ok' | 'error' | 'judge_error'
                error_message      TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_results_model  ON results(model_id);
            CREATE INDEX IF NOT EXISTS idx_results_task   ON results(task_id);
            CREATE INDEX IF NOT EXISTS idx_results_run    ON results(run_id);
        """)
        _migrate(conn)


def _migrate(conn: sqlite3.Connection) -> None:
    """Add columns that older databases lack. Existing rows get status='ok'."""
    cols = {row["name"] for row in conn.execute("PRAGMA table_info(results)")}
    if "status" not in cols:
        conn.execute("ALTER TABLE results ADD COLUMN status TEXT NOT NULL DEFAULT 'ok'")
    if "error_message" not in cols:
        conn.execute("ALTER TABLE results ADD COLUMN error_message TEXT")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_results_status ON results(status)")


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------

def upsert_model(model_id: str, name: str, provider: str, model_type: str) -> None:
    with get_connection() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO models (id, name, provider, type)
               VALUES (?, ?, ?, ?)""",
            (model_id, name, provider, model_type),
        )


def get_all_models() -> list[dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM models ORDER BY name").fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Task helpers
# ---------------------------------------------------------------------------

def upsert_tasks(tasks: list[dict[str, Any]]) -> None:
    with get_connection() as conn:
        conn.executemany(
            """INSERT OR REPLACE INTO tasks (id, category, prompt, reference_answer, scoring_method)
               VALUES (:id, :category, :prompt, :reference_answer, :scoring_method)""",
            tasks,
        )


def get_all_tasks() -> list[dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM tasks ORDER BY category, id").fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Run helpers
# ---------------------------------------------------------------------------

def create_run() -> int:
    with get_connection() as conn:
        cur = conn.execute("INSERT INTO runs DEFAULT VALUES")
        return cur.lastrowid


def finish_run(run_id: int, status: str = "completed") -> None:
    with get_connection() as conn:
        conn.execute(
            "UPDATE runs SET finished_at = datetime('now'), status = ? WHERE id = ?",
            (status, run_id),
        )


def fail_stale_runs() -> int:
    """Mark any runs still in 'running' state as 'failed'. Returns number of runs cleaned up."""
    with get_connection() as conn:
        cur = conn.execute(
            "UPDATE runs SET finished_at = datetime('now'), status = 'failed' WHERE status = 'running'"
        )
        return cur.rowcount


def reset_results() -> None:
    """Delete all results and runs from the database."""
    with get_connection() as conn:
        conn.executescript("DELETE FROM results; DELETE FROM runs;")


# ---------------------------------------------------------------------------
# Result helpers
# ---------------------------------------------------------------------------

def insert_result(
    run_id: int,
    model_id: str,
    task_id: str,
    run_index: int,
    model_answer: str | None,
    correctness_score: float | None,
    latency_ms: float | None,
    cost_per_query: float = 0.0,
    status: str = "ok",
    error_message: str | None = None,
) -> None:
    """
    Persist one result. status is 'ok', 'error' (model call failed) or
    'judge_error' (answer exists, scoring failed). Only 'ok' rows count in statistics,
    so non-ok rows should carry NULL for the values that could not be measured.
    """
    with get_connection() as conn:
        conn.execute(
            """INSERT INTO results
               (run_id, model_id, task_id, run_index, model_answer,
                correctness_score, latency_ms, cost_per_query, status, error_message)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (run_id, model_id, task_id, run_index, model_answer,
             correctness_score, latency_ms, cost_per_query, status, error_message),
        )


def get_leaderboard() -> list[dict[str, Any]]:
    """
    Aggregate per-model stats across all completed runs.
    Returns one row per model with overall_score, avg correctness, latency, consistency.
    """
    query = """
        WITH per_model_task AS (
            -- average correctness and stddev proxy across run_index repetitions
            SELECT
                r.model_id,
                t.category,
                r.task_id,
                AVG(r.correctness_score)                                AS avg_correctness,
                -- SQLite has no STDDEV; use variance approximation manually
                AVG(r.correctness_score * r.correctness_score)
                    - AVG(r.correctness_score) * AVG(r.correctness_score) AS variance,
                AVG(r.latency_ms)                                        AS avg_latency
            FROM results r
            JOIN tasks t ON t.id = r.task_id
            WHERE r.status = 'ok'
            GROUP BY r.model_id, r.task_id
        ),
        per_model AS (
            SELECT
                model_id,
                AVG(avg_correctness)        AS correctness,
                AVG(avg_latency)            AS latency_ms,
                AVG(SQRT(MAX(variance, 0))) AS consistency_std
            FROM per_model_task
            GROUP BY model_id
        ),
        valid_counts AS (
            SELECT model_id, COUNT(*) AS n_valid
            FROM results WHERE status = 'ok'
            GROUP BY model_id
        ),
        total_counts AS (
            SELECT model_id, COUNT(*) AS n_total
            FROM results
            GROUP BY model_id
        )
        SELECT
            m.id        AS model_id,
            m.name,
            m.type,
            pm.correctness,
            pm.latency_ms,
            pm.consistency_std,
            vc.n_valid,
            tc.n_total,
            -- overall_score: correctness 60%, latency 20% (inverted, capped at 5s), consistency 20%
            ROUND(
                0.6 * pm.correctness
                + 0.2 * (5.0 * MAX(0, (5000 - pm.latency_ms) / 5000.0))
                + 0.2 * (5.0 - MIN(pm.consistency_std, 5.0)),
            3) AS overall_score
        FROM per_model pm
        JOIN models m ON m.id = pm.model_id
        JOIN valid_counts vc ON vc.model_id = pm.model_id
        JOIN total_counts tc ON tc.model_id = pm.model_id
        ORDER BY overall_score DESC
    """
    with get_connection() as conn:
        rows = conn.execute(query).fetchall()
    return [dict(r) for r in rows]


def get_model_detail(model_id: str) -> dict[str, Any]:
    """Return per-category scores and all individual task results for one model."""
    with get_connection() as conn:
        # Per-category averages
        cat_rows = conn.execute(
            """SELECT t.category, ROUND(AVG(r.correctness_score), 3) AS avg_score
               FROM results r JOIN tasks t ON t.id = r.task_id
               WHERE r.model_id = ? AND r.status = 'ok'
               GROUP BY t.category""",
            (model_id,),
        ).fetchall()

        # All individual results (most recent run_index for each task)
        task_rows = conn.execute(
            """SELECT r.task_id, t.category, t.prompt, t.reference_answer,
                      r.run_index, r.model_answer,
                      r.correctness_score, r.latency_ms, r.cost_per_query,
                      r.status, r.error_message
               FROM results r JOIN tasks t ON t.id = r.task_id
               WHERE r.model_id = ?
               ORDER BY t.category, r.task_id, r.run_index""",
            (model_id,),
        ).fetchall()

    return {
        "model_id": model_id,
        "category_scores": [dict(r) for r in cat_rows],
        "task_results": [dict(r) for r in task_rows],
    }
