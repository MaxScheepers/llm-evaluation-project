"""
SQLite storage for the LLM Evaluation Framework: schema, writes and simple reads.
The aggregated statistics are in leaderboard.py.
Schema: models, tasks, runs (evaluation sessions), and results (per-task scores).
"""

import hashlib
import json
import sqlite3
from typing import Any

from config import DB_PATH
from scoring import SCORING_VERSION, judge_checks, unit_test_cases

# Dataset that tasks and runs belong to when none is given.
DEFAULT_DATASET = "basic"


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
                scoring_method   TEXT NOT NULL,  -- see scoring.SCORING_METHODS
                dataset          TEXT NOT NULL DEFAULT 'basic',
                tests            TEXT,           -- unit_tests only: JSON list of asserts; else NULL
                rubric           TEXT            -- llm_judge only: JSON {"must", "must_not"}; else NULL
            );

            CREATE TABLE IF NOT EXISTS runs (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                started_at  TEXT DEFAULT (datetime('now')),
                finished_at TEXT,
                status      TEXT DEFAULT 'running',  -- 'running' | 'completed' | 'failed'
                repetitions INTEGER NOT NULL DEFAULT 1,
                tasks_per_category INTEGER,  -- NULL = all tasks
                judge_model TEXT,            -- NULL = the run used no llm_judge task
                judge_prompt_hash TEXT,      -- fingerprint of the judge prompt used
                dataset     TEXT NOT NULL DEFAULT 'basic',
                generation_config TEXT,      -- JSON sampling settings of the tested models; NULL = not recorded
                scoring_version   INTEGER    -- scoring.SCORING_VERSION; NULL = before versioning (v1)
            );

            CREATE TABLE IF NOT EXISTS results (
                id                 INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id             INTEGER NOT NULL REFERENCES runs(id),
                model_id           TEXT NOT NULL REFERENCES models(id),
                task_id            TEXT NOT NULL REFERENCES tasks(id),
                run_index          INTEGER NOT NULL,  -- repetition, counted from 0
                model_answer       TEXT,
                correctness_score  REAL,
                latency_ms         REAL,
                scored_at          TEXT DEFAULT (datetime('now')),
                status             TEXT NOT NULL DEFAULT 'ok',  -- 'ok' | 'error' | 'judge_error'
                error_message      TEXT,
                judge_correctness  REAL,   -- llm_judge only: the three criteria (1-5)
                judge_completeness REAL,
                judge_clarity      REAL,
                judge_reasoning    TEXT,
                judge_model        TEXT,
                judge_raw          TEXT,   -- raw judge output, also kept when it was unusable
                task_hash          TEXT    -- fingerprint of the task when the result was made
            );

            CREATE INDEX IF NOT EXISTS idx_results_model  ON results(model_id);
            CREATE INDEX IF NOT EXISTS idx_results_task   ON results(task_id);
            CREATE INDEX IF NOT EXISTS idx_results_run    ON results(run_id);
            CREATE INDEX IF NOT EXISTS idx_results_status ON results(status);
        """)
        # Added with scoring version 5; databases created before lack the column.
        if "rubric" not in {row["name"] for row in conn.execute("PRAGMA table_info(tasks)")}:
            conn.execute("ALTER TABLE tasks ADD COLUMN rubric TEXT")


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

def _task_tests(task: dict[str, Any]) -> list[str] | None:
    """The task's unit tests as a list. Tasks read from the database hold them as JSON text."""
    tests = task.get("tests")
    if isinstance(tests, str):
        tests = json.loads(tests)
    if tests is not None and not (isinstance(tests, list) and all(isinstance(t, str) for t in tests)):
        # The dataset loader rejects this already; fail clearly if a task gets here anyway.
        raise ValueError(f"task {task.get('id')!r}: 'tests' must be a list of strings, got {tests!r}")
    return tests or None


def task_rubric(task: dict[str, Any]) -> dict[str, list[str]] | None:
    """The checklist of an llm_judge task. Dataset files hold it as "must" and "must_not",
    the database as JSON text in "rubric"."""
    rubric = task.get("rubric")
    if isinstance(rubric, str):
        return json.loads(rubric)
    if rubric is None and task.get("must"):
        return {"must": task["must"], "must_not": task.get("must_not", [])}
    return rubric


def upsert_tasks(tasks: list[dict[str, Any]]) -> None:
    rows = []
    for t in tasks:
        tests = _task_tests(t)
        rubric = task_rubric(t)
        rows.append({
            "dataset": DEFAULT_DATASET, **t,
            "tests": json.dumps(tests) if tests else None,
            "rubric": json.dumps(rubric, ensure_ascii=False) if rubric else None,
        })
    with get_connection() as conn:
        conn.executemany(
            """INSERT OR REPLACE INTO tasks
                   (id, category, prompt, reference_answer, scoring_method, dataset, tests, rubric)
               VALUES (:id, :category, :prompt, :reference_answer, :scoring_method, :dataset, :tests, :rubric)""",
            rows,
        )


def task_hash(task: dict[str, Any]) -> str:
    """
    Fingerprint of what defines a task: prompt, reference answer, scoring method and, where
    present, the unit tests or the judge checklist. A result stores it, so a later change to
    the task can be detected. Tasks without them hash as before the tests existed, so their old results stay valid.
    """
    parts: list[Any] = [task["prompt"], task["reference_answer"], task["scoring_method"]]
    tests = _task_tests(task)
    if tests:
        parts.append(tests)
    rubric = task_rubric(task)
    if rubric:
        parts.append(rubric)
    payload = json.dumps(parts, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def get_all_tasks() -> list[dict[str, Any]]:
    """All tasks, with `tests` and `rubric` decoded (None for tasks without them)."""
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM tasks ORDER BY category, id").fetchall()
    return [{**dict(r), "tests": _task_tests(dict(r)), "rubric": task_rubric(dict(r))} for r in rows]


# ---------------------------------------------------------------------------
# Run helpers
# ---------------------------------------------------------------------------

def create_run(
    repetitions: int = 1,
    tasks_per_category: int | None = None,
    judge_model: str | None = None,
    dataset: str = DEFAULT_DATASET,
    judge_prompt_hash: str | None = None,
    generation_config: dict[str, Any] | None = None,
    scoring_version: int = SCORING_VERSION,
) -> int:
    """A new run. Its scores come from the current code, so it gets the current scoring version."""
    with get_connection() as conn:
        cur = conn.execute(
            "INSERT INTO runs (repetitions, tasks_per_category, judge_model, dataset, judge_prompt_hash, "
            "generation_config, scoring_version) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                repetitions, tasks_per_category, judge_model, dataset, judge_prompt_hash,
                json.dumps(generation_config) if generation_config is not None else None,
                scoring_version,
            ),
        )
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
    status: str = "ok",
    error_message: str | None = None,
    judge_correctness: float | None = None,
    judge_completeness: float | None = None,
    judge_clarity: float | None = None,
    judge_reasoning: str | None = None,
    judge_model: str | None = None,
    judge_raw: str | None = None,
    task_hash: str | None = None,
) -> None:
    """
    Persist one result. status is 'ok', 'error' (model call failed) or
    'judge_error' (answer exists, scoring failed). Only 'ok' rows count in statistics,
    so non-ok rows should carry NULL for the values that could not be measured.
    The judge_* values and task_hash record how the result came about (see traceability).
    """
    with get_connection() as conn:
        conn.execute(
            """INSERT INTO results
               (run_id, model_id, task_id, run_index, model_answer,
                correctness_score, latency_ms, status, error_message,
                judge_correctness, judge_completeness, judge_clarity, judge_reasoning,
                judge_model, judge_raw, task_hash)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (run_id, model_id, task_id, run_index, model_answer,
             correctness_score, latency_ms, status, error_message,
             judge_correctness, judge_completeness, judge_clarity, judge_reasoning,
             judge_model, judge_raw, task_hash),
        )


# A run whose scores may be aggregated: finished, and scored with the current formulas.
# Runs from before versioning have scoring_version NULL, which means version 1.
# Uses the named parameter :scoring_version.
COMPARABLE_RUN = "status = 'completed' AND COALESCE(scoring_version, 1) = :scoring_version"


def with_task_changed(row: sqlite3.Row) -> dict[str, Any]:
    """Result row as a dict, plus task_changed (the task was edited after the result was
    made; results without a stored hash count as unchanged), unit_tests and judge_checks."""
    result = dict(row)
    stored = result["task_hash"]
    result["task_changed"] = stored is not None and stored != task_hash(result)
    result["unit_tests"] = _unit_test_results(result)
    result["judge_checks"] = judge_checks(result["judge_raw"])
    del result["scoring_method"]
    del result["tests"]  # only needed above; the tasks page shows them
    del result["rubric"]
    return result


def _unit_test_results(result: dict[str, Any]) -> list[dict[str, Any]] | None:
    """Pass or fail per test of a valid unit_tests result. None for other results, and
    for a changed task: its current tests are not the ones the result was scored with."""
    if result["scoring_method"] != "unit_tests" or result["status"] != "ok" or result["task_changed"]:
        return None
    tests = _task_tests(result)
    if not tests or result["correctness_score"] is None:
        return None
    return unit_test_cases(tests, result["correctness_score"], result["error_message"])


# ---------------------------------------------------------------------------
# Tasks and runs for the UI
# ---------------------------------------------------------------------------

def get_task_stats() -> dict[str, dict[str, Any]]:
    """Per task over all comparable runs (as scope "all"): valid results and their average score."""
    with get_connection() as conn:
        rows = conn.execute(
            f"""SELECT task_id, COUNT(*) AS n_valid, AVG(correctness_score) AS avg_score
                FROM results
                WHERE status = 'ok' AND correctness_score IS NOT NULL
                  AND run_id IN (SELECT id FROM runs WHERE {COMPARABLE_RUN})
                GROUP BY task_id""",
            {"scoring_version": SCORING_VERSION},
        ).fetchall()
    return {r["task_id"]: {"n_valid": r["n_valid"], "avg_score": r["avg_score"]} for r in rows}


def get_task_coverage(dataset: str) -> dict[str, int]:
    """
    Per task of `dataset`: in how many comparable runs (as scope "all") it has at least one
    result. A limited run picks the least covered tasks, so small runs rotate through the dataset.
    """
    with get_connection() as conn:
        rows = conn.execute(
            f"""SELECT task_id, COUNT(DISTINCT run_id) AS n_runs
                FROM results
                WHERE run_id IN (SELECT id FROM runs WHERE {COMPARABLE_RUN} AND dataset = :dataset)
                GROUP BY task_id""",
            {"scoring_version": SCORING_VERSION, "dataset": dataset},
        ).fetchall()
    return {r["task_id"]: r["n_runs"] for r in rows}


def count_comparable_runs(dataset: str) -> int:
    """Number of comparable runs of `dataset`. Changes only when a run finishes."""
    with get_connection() as conn:
        row = conn.execute(
            f"SELECT COUNT(*) AS n FROM runs WHERE {COMPARABLE_RUN} AND dataset = :dataset",
            {"scoring_version": SCORING_VERSION, "dataset": dataset},
        ).fetchone()
    return row["n"]


def _run_dict(row: sqlite3.Row) -> dict[str, Any]:
    """
    A run row as a dict, with generation_config decoded from JSON and `comparable`: whether
    the run counts in scope "all"/"last" (completed and scored with the current formulas,
    the same rule as COMPARABLE_RUN). The UI uses it to explain why older runs are hidden.
    """
    run = dict(row)
    config = run.get("generation_config")
    run["generation_config"] = json.loads(config) if config else None
    run["comparable"] = run["status"] == "completed" and (run["scoring_version"] or 1) == SCORING_VERSION
    return run


def get_run(run_id: int) -> dict[str, Any] | None:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
    return _run_dict(row) if row else None


def list_runs() -> list[dict[str, Any]]:
    """Every run, newest first."""
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM runs ORDER BY id DESC").fetchall()
    return [_run_dict(r) for r in rows]


def get_run_results(run_id: int) -> list[dict[str, Any]]:
    """Every result of one run, with model, task and judge details. Nothing is aggregated."""
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT r.id, r.model_id, m.name AS model_name, m.type AS model_type,
                      r.task_id, t.category, t.prompt, t.reference_answer, t.scoring_method, t.tests, t.rubric,
                      r.run_index, r.model_answer, r.correctness_score, r.latency_ms,
                      r.status, r.error_message,
                      r.judge_correctness, r.judge_completeness, r.judge_clarity,
                      r.judge_reasoning, r.judge_model, r.judge_raw,
                      r.task_hash, r.scored_at
               FROM results r
               JOIN tasks t  ON t.id = r.task_id
               JOIN models m ON m.id = r.model_id
               WHERE r.run_id = ?
               ORDER BY t.category, r.task_id, m.name, r.run_index""",
            (run_id,),
        ).fetchall()
    results = []
    for row in rows:
        result = with_task_changed(row)
        results.append(result)
    return results
