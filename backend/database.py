"""
SQLite storage for the LLM Evaluation Framework: schema, writes and simple reads.
The aggregated statistics are in leaderboard.py.
Schema: models, tasks, runs (evaluation sessions), and results (per-task scores).
"""

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from config import DB_PATH, JUDGE_MODEL
from scoring import JUDGE_PROMPT_HASH, SCORING_VERSION, judge_checks

# Dataset that tasks and runs belong to when none is given.
DEFAULT_DATASET = "basic"


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    """One transaction on its own connection: commit at the end of the block, rollback if
    it raises, and close the connection in both cases."""
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        with conn:  # sqlite3's own context manager commits or rolls back, but never closes
            yield conn
    finally:
        conn.close()


# Columns added after the first schema; databases created before lack them. Old rows keep
# NULL, nothing is converted.
_ADDED_COLUMNS = (
    ("tasks", "rubric", "TEXT"),
    ("results", "score_details", "TEXT"),
    ("results", "finish_reason", "TEXT"),
    ("tasks", "current_hash", "TEXT"),
    ("results", "prompt_tokens", "INTEGER"),
    ("results", "completion_tokens", "INTEGER"),
    ("results", "cost_usd", "REAL"),
    ("results", "judge_cost_usd", "REAL"),
    ("models", "active", "INTEGER NOT NULL DEFAULT 1"),
)


def init_db() -> None:
    """Create all tables if they don't exist."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with get_connection() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS models (
                id          TEXT PRIMARY KEY,
                name        TEXT NOT NULL,
                provider    TEXT NOT NULL,  -- 'ollama' | 'openrouter'
                type        TEXT NOT NULL,  -- 'local' | 'cloud'
                created_at  TEXT DEFAULT (datetime('now')),
                active      INTEGER NOT NULL DEFAULT 1  -- 0 = no longer in config.py: hidden everywhere
            );

            CREATE TABLE IF NOT EXISTS tasks (
                id               TEXT PRIMARY KEY,
                category         TEXT NOT NULL,  -- 'factual' | 'reasoning' | 'code' | 'summarization'
                prompt           TEXT NOT NULL,
                reference_answer TEXT NOT NULL,
                scoring_method   TEXT NOT NULL,  -- see scoring.SCORING_METHODS
                dataset          TEXT NOT NULL DEFAULT 'basic',
                tests            TEXT,           -- unit_tests only: JSON list of asserts; else NULL
                rubric           TEXT,           -- llm_judge only: JSON {"must", "must_not"}; else NULL
                current_hash     TEXT            -- task_hash of the task today; NULL = no longer in a dataset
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
                scoring_version   INTEGER    -- scoring.SCORING_VERSION; NULL = before versioning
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
                status             TEXT NOT NULL DEFAULT 'ok',  -- 'ok' | 'error' | 'judge_error'
                error_message      TEXT,   -- why the model call or the scoring failed; else NULL
                finish_reason      TEXT,   -- why the model stopped; "length" = cut off at the output limit
                score_details      TEXT,   -- JSON {"note", "failure_type", "unit_tests"}, see ScoredAnswer
                judge_reasoning    TEXT,
                judge_model        TEXT,
                judge_raw          TEXT,   -- raw judge output, also kept when it was unusable
                task_hash          TEXT,   -- fingerprint of the task when the result was made
                prompt_tokens      INTEGER,
                completion_tokens  INTEGER,
                cost_usd           REAL,   -- cost of the tested model's call; NULL = local or unknown
                judge_cost_usd     REAL    -- cost of the judge call for this result; not the model's
            );

            CREATE INDEX IF NOT EXISTS idx_results_model  ON results(model_id);
            CREATE INDEX IF NOT EXISTS idx_results_task   ON results(task_id);
            CREATE INDEX IF NOT EXISTS idx_results_run    ON results(run_id);
            CREATE INDEX IF NOT EXISTS idx_results_status ON results(status);
        """)
        for table, column, column_type in _ADDED_COLUMNS:
            if column not in {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {column_type}")


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------

def upsert_model(model_id: str, name: str, provider: str, model_type: str) -> None:
    """Register a model that is about to run. A model that runs is a current one (active)."""
    with get_connection() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO models (id, name, provider, type, active)
               VALUES (?, ?, ?, ?, 1)""",
            (model_id, name, provider, model_type),
        )


def sync_models(current_ids: list[str]) -> None:
    """
    Mark the models of config.py as active and every other model as inactive. Inactive
    models keep their rows and results, but no board, model page or task average shows
    them: they would otherwise narrow the tasks all ranked models share.
    """
    with get_connection() as conn:
        conn.execute("UPDATE models SET active = 0")
        conn.executemany("UPDATE models SET active = 1 WHERE id = ?", [(i,) for i in current_ids])


def get_all_models() -> list[dict[str, Any]]:
    """The active models."""
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT id, name, provider, type, created_at FROM models WHERE active = 1 ORDER BY name"
        ).fetchall()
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


def upsert_tasks(tasks: list[dict[str, Any]], retire_others: bool = False) -> None:
    """
    Insert or update tasks. With retire_others, `tasks` is the full list of all datasets:
    any other task in the database is marked as removed. It stays in the table, because
    old results refer to it.
    """
    rows = []
    for t in tasks:
        tests = _task_tests(t)
        rubric = task_rubric(t)
        rows.append({
            "dataset": DEFAULT_DATASET, **t,
            "tests": json.dumps(tests) if tests else None,
            "rubric": json.dumps(rubric, ensure_ascii=False) if rubric else None,
            "current_hash": task_hash(t),
        })
    with get_connection() as conn:
        if retire_others:
            conn.execute("UPDATE tasks SET current_hash = NULL")
        conn.executemany(
            """INSERT OR REPLACE INTO tasks
                   (id, category, prompt, reference_answer, scoring_method, dataset, tests, rubric,
                    current_hash)
               VALUES (:id, :category, :prompt, :reference_answer, :scoring_method, :dataset, :tests, :rubric,
                       :current_hash)""",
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
        # Not executescript: it would commit between the two statements.
        conn.execute("DELETE FROM results")
        conn.execute("DELETE FROM runs")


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
    judge_reasoning: str | None = None,
    judge_model: str | None = None,
    judge_raw: str | None = None,
    task_hash: str | None = None,
    score_details: dict[str, Any] | None = None,
    finish_reason: str | None = None,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    cost_usd: float | None = None,
    judge_cost_usd: float | None = None,
) -> None:
    """
    Persist one result. status is 'ok', 'error' (model call failed) or
    'judge_error' (answer exists, scoring failed). Only 'ok' rows count in statistics,
    so non-ok rows should carry NULL for the values that could not be measured.
    score_details says why an 'ok' row lost points (see scoring.ScoredAnswer.details).
    The judge_* values and task_hash record how the result came about (see traceability).
    """
    with get_connection() as conn:
        conn.execute(
            """INSERT INTO results
               (run_id, model_id, task_id, run_index, model_answer,
                correctness_score, latency_ms, status, error_message,
                judge_reasoning, judge_model, judge_raw, task_hash, score_details,
                finish_reason, prompt_tokens, completion_tokens, cost_usd, judge_cost_usd)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (run_id, model_id, task_id, run_index, model_answer,
             correctness_score, latency_ms, status, error_message,
             judge_reasoning, judge_model, judge_raw, task_hash,
             json.dumps(score_details, ensure_ascii=False) if score_details else None,
             finish_reason, prompt_tokens, completion_tokens, cost_usd, judge_cost_usd),
        )


def get_judge_errors(run_id: int) -> list[dict[str, Any]]:
    """The results of a run the judge failed on, with what rescoring them needs."""
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT id, task_id, model_answer, task_hash, judge_cost_usd FROM results
               WHERE run_id = ? AND status = 'judge_error' AND model_answer IS NOT NULL
               ORDER BY id""",
            (run_id,),
        ).fetchall()
    return [dict(r) for r in rows]


# The columns a rescoring may change; everything about the model's answer stays.
_SCORE_COLUMNS = ("status", "error_message", "correctness_score", "score_details", "judge_reasoning",
                  "judge_model", "judge_raw", "judge_cost_usd")


def update_scored_result(result_id: int, **values: Any) -> None:
    """Overwrite the scoring columns of one result (see evaluator.rescore_judge_errors)."""
    unknown = set(values) - set(_SCORE_COLUMNS)
    if unknown:
        raise ValueError(f"not a scoring column: {sorted(unknown)}")
    if "score_details" in values:
        details = values["score_details"]
        values["score_details"] = json.dumps(details, ensure_ascii=False) if details else None
    assignments = ", ".join(f"{column} = :{column}" for column in values)  # names checked above
    with get_connection() as conn:
        conn.execute(f"UPDATE results SET {assignments} WHERE id = :id", {**values, "id": result_id})


# A run whose scores may be aggregated: finished, and scored with the current formulas.
# Runs from before versioning have scoring_version NULL and never match.
# Uses the named parameter :scoring_version.
COMPARABLE_RUN = "status = 'completed' AND scoring_version = :scoring_version"

# Which results of a comparable run may be aggregated: both fragments below must hold.
# They expect the results table under the alias r.
# The task still exists and has not been edited since (results without a hash count as unedited).
TASK_IS_CURRENT = """EXISTS (
    SELECT 1 FROM tasks task WHERE task.id = r.task_id AND task.current_hash IS NOT NULL
      AND (r.task_hash IS NULL OR r.task_hash = task.current_hash))"""
# The judge that took part is today's: model and prompts. Needed for llm_judge tasks and for
# rule tasks of a run that had a judge (it reads badly formatted answers; leaving out only
# those answers would flatter a model). Unit tests never involve it. Uses the named
# parameters :judge_model and :judge_prompt_hash.
JUDGE_IS_CURRENT = """EXISTS (
    SELECT 1 FROM tasks task JOIN runs run ON run.id = r.run_id WHERE task.id = r.task_id
      AND (task.scoring_method = 'unit_tests'
           OR (task.scoring_method != 'llm_judge' AND run.judge_model IS NULL)
           OR (run.judge_model = :judge_model AND run.judge_prompt_hash = :judge_prompt_hash)))"""
COMPARABLE_RESULT = f"{TASK_IS_CURRENT} AND {JUDGE_IS_CURRENT}"
# The result belongs to a model of the current configuration (see sync_models).
MODEL_IS_ACTIVE = "r.model_id IN (SELECT id FROM models WHERE active = 1)"


def comparable_params() -> dict[str, Any]:
    """The named parameters of COMPARABLE_RUN and COMPARABLE_RESULT."""
    return {"scoring_version": SCORING_VERSION, "judge_model": JUDGE_MODEL,
            "judge_prompt_hash": JUDGE_PROMPT_HASH}


def result_dict(row: sqlite3.Row) -> dict[str, Any]:
    """
    A result row, joined with its task, as the API returns it. Adds task_changed (the task
    was edited after the result was made; results without a stored hash count as unchanged)
    and judge_checks, and unpacks score_details into score_note, failure_type and
    unit_tests (None for results without them, and for results made before they existed).
    """
    result = dict(row)
    stored = result["task_hash"]
    result["task_changed"] = stored is not None and stored != task_hash(result)
    details = json.loads(result.pop("score_details") or "{}")
    result["score_note"] = details.get("note")
    result["failure_type"] = details.get("failure_type")
    result["unit_tests"] = details.get("unit_tests")
    result["judge_checks"] = judge_checks(result["judge_raw"])
    del result["scoring_method"]
    del result["tests"]  # only needed above; the tasks page shows them
    del result["rubric"]
    return result


# ---------------------------------------------------------------------------
# Tasks and runs for the UI
# ---------------------------------------------------------------------------

def get_task_stats() -> dict[str, dict[str, Any]]:
    """Per task, over the results that scope "all" counts: valid results and their average score."""
    with get_connection() as conn:
        rows = conn.execute(
            f"""SELECT r.task_id, COUNT(*) AS n_valid, AVG(r.correctness_score) AS avg_score
                FROM results r
                WHERE r.status = 'ok' AND r.correctness_score IS NOT NULL
                  AND r.run_id IN (SELECT id FROM runs WHERE {COMPARABLE_RUN})
                  AND {COMPARABLE_RESULT} AND {MODEL_IS_ACTIVE}
                GROUP BY r.task_id""",
            comparable_params(),
        ).fetchall()
    return {r["task_id"]: {"n_valid": r["n_valid"], "avg_score": r["avg_score"]} for r in rows}


def get_task_coverage(dataset: str) -> dict[str, int]:
    """
    Per task of `dataset`: in how many comparable runs it has at least one result that
    scope "all" counts. A limited run picks the least covered tasks, so small runs rotate
    through the dataset, and an edited task starts again at zero.
    """
    with get_connection() as conn:
        rows = conn.execute(
            f"""SELECT r.task_id, COUNT(DISTINCT r.run_id) AS n_runs
                FROM results r
                WHERE r.run_id IN (SELECT id FROM runs WHERE {COMPARABLE_RUN} AND dataset = :dataset)
                  AND {COMPARABLE_RESULT}
                GROUP BY r.task_id""",
            {**comparable_params(), "dataset": dataset},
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
    run["comparable"] = run["status"] == "completed" and run["scoring_version"] == SCORING_VERSION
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


def _run_result_filter(
    run_id: int, model_id: str | None, task_id: str | None, status: str | None
) -> tuple[str, dict[str, Any]]:
    """WHERE clause and parameters for the results of one run, optionally narrowed down."""
    clauses, params = ["r.run_id = :run_id"], {"run_id": run_id}
    for column, value in (("model_id", model_id), ("task_id", task_id), ("status", status)):
        if value is not None:
            clauses.append(f"r.{column} = :{column}")  # column names are fixed above
            params[column] = value
    return " AND ".join(clauses), params


def get_run_results(
    run_id: int,
    model_id: str | None = None,
    task_id: str | None = None,
    status: str | None = None,
    limit: int | None = None,
    offset: int = 0,
) -> list[dict[str, Any]]:
    """
    The results of one run, with model, task and judge details. Nothing is aggregated.
    Without filters and limit: all of them. The order is stable, so offset pages through it.
    """
    where, params = _run_result_filter(run_id, model_id, task_id, status)
    page = ""
    if limit is not None:
        page = " LIMIT :limit OFFSET :offset"
        params = {**params, "limit": limit, "offset": offset}
    with get_connection() as conn:
        rows = conn.execute(
            f"""SELECT r.id, r.model_id, m.name AS model_name, m.type AS model_type,
                      r.task_id, t.category, t.prompt, t.reference_answer, t.scoring_method, t.tests, t.rubric,
                      r.run_index, r.model_answer, r.correctness_score AS quality_score, r.latency_ms,
                      r.prompt_tokens, r.completion_tokens, r.cost_usd, r.judge_cost_usd,
                      r.status, r.error_message, r.score_details, r.finish_reason,
                      r.judge_reasoning, r.judge_model, r.judge_raw,
                      r.task_hash
               FROM results r
               JOIN tasks t  ON t.id = r.task_id
               JOIN models m ON m.id = r.model_id
               WHERE {where}
               ORDER BY t.category, r.task_id, m.name, r.run_index, r.id{page}""",
            params,
        ).fetchall()
    return [result_dict(row) for row in rows]


def count_run_results(
    run_id: int, model_id: str | None = None, task_id: str | None = None, status: str | None = None
) -> int:
    """How many results get_run_results returns without limit for the same filters."""
    where, params = _run_result_filter(run_id, model_id, task_id, status)
    with get_connection() as conn:
        return conn.execute(f"SELECT COUNT(*) AS n FROM results r WHERE {where}", params).fetchone()["n"]


def get_cost_history(dataset: str, generation_config: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Average cost per model and task in the comparable runs of `dataset`, for cost estimates.

    Only results that would count in the leaderboard (current scoring, unedited task, today's
    judge) and runs with today's generation settings count: a run with another judge or with
    reasoning on cost something else. n_cost counts the results with a reported cost (local
    models have none); a missing judge cost means no judge call and counts as 0.
    """
    with get_connection() as conn:
        rows = conn.execute(
            f"""SELECT r.model_id, r.task_id, COUNT(*) AS n,
                       COUNT(r.cost_usd) AS n_cost, AVG(r.cost_usd) AS avg_cost_usd,
                       AVG(COALESCE(r.judge_cost_usd, 0)) AS avg_judge_cost_usd
                FROM results r
                WHERE r.run_id IN (SELECT id FROM runs WHERE {COMPARABLE_RUN}
                                   AND dataset = :dataset AND generation_config = :generation_config)
                  AND {COMPARABLE_RESULT}
                GROUP BY r.model_id, r.task_id
                ORDER BY r.model_id, r.task_id""",
            {**comparable_params(), "dataset": dataset, "generation_config": json.dumps(generation_config)},
        ).fetchall()
    return [dict(row) for row in rows]
