"""
SQLite database setup and query functions for the LLM Evaluation Framework.
Schema: models, tasks, runs (evaluation sessions), and results (per-task scores).
"""

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any, Literal

import numpy as np

import stats
from scoring import SCORING_VERSION

# In the container __file__ is /app/database.py, so this resolves to /app/results/eval.db,
# which matches the compose volume ./results:/app/results.
DB_PATH = Path(__file__).parent / "results" / "eval.db"

# Consistency (std across repetitions) is only meaningful with enough repetitions.
MIN_REPS_FOR_CONSISTENCY = 3

# Share of a model's results that must be valid (status 'ok') for it to be ranked.
MIN_VALID_SHARE = 0.9

# Dataset that tasks and runs belong to when none is given (and for rows from before datasets existed).
DEFAULT_DATASET = "basic"

# "all": every comparable run together.  "last": the newest comparable run.
# An int: exactly that run, comparable or not.
Scope = Literal["all", "last"] | int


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
                tests            TEXT            -- unit_tests only: JSON list of asserts; else NULL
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
        """)
        _migrate(conn)


# Columns that record how a result came about. Old databases lack them; they stay NULL there.
RESULT_TRACE_COLUMNS = {
    "judge_correctness": "REAL",
    "judge_completeness": "REAL",
    "judge_clarity": "REAL",
    "judge_reasoning": "TEXT",
    "judge_model": "TEXT",
    "judge_raw": "TEXT",
    "task_hash": "TEXT",
}


def _migrate(conn: sqlite3.Connection) -> None:
    """Add columns that older databases lack. Existing rows get status='ok'."""
    cols = {row["name"] for row in conn.execute("PRAGMA table_info(results)")}
    if "status" not in cols:
        conn.execute("ALTER TABLE results ADD COLUMN status TEXT NOT NULL DEFAULT 'ok'")
    if "error_message" not in cols:
        conn.execute("ALTER TABLE results ADD COLUMN error_message TEXT")
    for column, sql_type in RESULT_TRACE_COLUMNS.items():
        if column not in cols:
            conn.execute(f"ALTER TABLE results ADD COLUMN {column} {sql_type}")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_results_status ON results(status)")

    if "cost_per_query" in cols:
        # Cost tracking was removed. The column has a default, so a failed drop is harmless.
        try:
            conn.execute("ALTER TABLE results DROP COLUMN cost_per_query")
        except sqlite3.OperationalError:
            pass

    run_cols = {row["name"] for row in conn.execute("PRAGMA table_info(runs)")}
    if "repetitions" not in run_cols:
        conn.execute("ALTER TABLE runs ADD COLUMN repetitions INTEGER NOT NULL DEFAULT 1")
        # Old runs did not record it. Derive it from the stored repetition indexes.
        conn.execute(
            """UPDATE runs SET repetitions = COALESCE(
                   (SELECT MAX(run_index) + 1 FROM results WHERE results.run_id = runs.id), 1)"""
        )
    if "tasks_per_category" not in run_cols:
        conn.execute("ALTER TABLE runs ADD COLUMN tasks_per_category INTEGER")
    if "judge_model" not in run_cols:
        conn.execute("ALTER TABLE runs ADD COLUMN judge_model TEXT")
    if "judge_prompt_hash" not in run_cols:
        conn.execute("ALTER TABLE runs ADD COLUMN judge_prompt_hash TEXT")
    if "generation_config" not in run_cols:
        conn.execute("ALTER TABLE runs ADD COLUMN generation_config TEXT")
    if "scoring_version" not in run_cols:
        conn.execute("ALTER TABLE runs ADD COLUMN scoring_version INTEGER")
    if "dataset" not in run_cols:
        conn.execute(f"ALTER TABLE runs ADD COLUMN dataset TEXT NOT NULL DEFAULT '{DEFAULT_DATASET}'")
    task_cols = {row["name"] for row in conn.execute("PRAGMA table_info(tasks)")}
    if "dataset" not in task_cols:
        conn.execute(f"ALTER TABLE tasks ADD COLUMN dataset TEXT NOT NULL DEFAULT '{DEFAULT_DATASET}'")
    if "tests" not in task_cols:
        conn.execute("ALTER TABLE tasks ADD COLUMN tests TEXT")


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


def upsert_tasks(tasks: list[dict[str, Any]]) -> None:
    rows = []
    for t in tasks:
        tests = _task_tests(t)
        rows.append({"dataset": DEFAULT_DATASET, **t, "tests": json.dumps(tests) if tests else None})
    with get_connection() as conn:
        conn.executemany(
            """INSERT OR REPLACE INTO tasks (id, category, prompt, reference_answer, scoring_method, dataset, tests)
               VALUES (:id, :category, :prompt, :reference_answer, :scoring_method, :dataset, :tests)""",
            rows,
        )


def task_hash(task: dict[str, Any]) -> str:
    """
    Fingerprint of what defines a task: prompt, reference answer, scoring method and, for
    unit_tests, the tests. A result stores it, so a later change to the task can be detected.
    Tasks without tests hash as before the tests existed, so their old results stay valid.
    """
    parts: list[Any] = [task["prompt"], task["reference_answer"], task["scoring_method"]]
    tests = _task_tests(task)
    if tests:
        parts.append(tests)
    payload = json.dumps(parts, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def get_all_tasks() -> list[dict[str, Any]]:
    """All tasks, with `tests` decoded to a list (None for tasks without tests)."""
    with get_connection() as conn:
        rows = conn.execute("SELECT * FROM tasks ORDER BY category, id").fetchall()
    return [{**dict(r), "tests": _task_tests(dict(r))} for r in rows]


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
_COMPARABLE_RUN = "status = 'completed' AND COALESCE(scoring_version, 1) = :scoring_version"


def _scope_filter(scope: Scope, dataset: str | None = None) -> tuple[str, dict[str, Any]]:
    """
    SQL fragment (results alias r) and named parameters that restrict results to a dataset
    and a scope. The fragment is never built from user text; values go in as parameters.

    Scope "all" is every completed run. Scope "last" is exactly one run: the latest
    completed one of the dataset, or, without a dataset, the latest of all. Both count
    only runs scored with the current formulas (SCORING_VERSION): scores of different
    versions are on different scales. A run id selects that run whatever its status and
    version, so an old or failed run can still be inspected.
    """
    sql = ""
    params: dict[str, Any] = {"scoring_version": SCORING_VERSION}
    if dataset is not None:
        sql += " AND r.run_id IN (SELECT id FROM runs WHERE dataset = :dataset)"
        params["dataset"] = dataset

    if scope == "all":
        # Only finished runs: a failed or still running run would mix half a run into the stats.
        sql += f" AND r.run_id IN (SELECT id FROM runs WHERE {_COMPARABLE_RUN})"
    elif scope == "last":
        if dataset is not None:
            sql += f" AND r.run_id = (SELECT MAX(id) FROM runs WHERE {_COMPARABLE_RUN} AND dataset = :dataset)"
        else:
            sql += f" AND r.run_id = (SELECT MAX(id) FROM runs WHERE {_COMPARABLE_RUN})"
    elif isinstance(scope, int) and not isinstance(scope, bool):
        sql += " AND r.run_id = :scope_run"
        params["scope_run"] = scope
    else:
        raise ValueError(f"Unknown scope: {scope!r}")
    return sql, params


def _overall_score(row: dict[str, Any]) -> float | None:
    """
    The overall score is the correctness (None for a model without any valid result).

    Consistency is reported but not scored: every model runs with temperature 0 and a
    fixed seed (models.GENERATION_CONFIG), so its std is close to 0 for all of them and
    would only add a constant. It shows how deterministic a model is, nothing more.
    Latency is reported but not scored either: local and cloud latencies are not
    comparable (hardware, model load times).
    """
    return round(row["correctness"], 3) if row["correctness"] is not None else None


def get_leaderboard(scope: Scope = "all", dataset: str | None = None) -> list[dict[str, Any]]:
    """
    Aggregate per-model stats from rows with status='ok' only, for one dataset
    (None = all datasets pooled; get_allrounder weights datasets equally instead).

    scope="all":  all runs together. scope="last": the latest completed run.
    scope=<int>:  exactly that run.
    Correctness and latency use every ok row. Consistency is the std across
    repetitions within one run, and only for runs with >= MIN_REPS_FOR_CONSISTENCY
    repetitions and tasks with >= 2 valid repetitions; otherwise it is None.
    The overall score is the correctness (see _overall_score).

    Each row also carries its uncertainty (see stats.py): n_tasks, a 95% bootstrap
    interval ci_low/ci_high (None below stats.MIN_TASKS_FOR_CI tasks), ci_rough (fewer
    than stats.MIN_TASKS_FOR_FIRM_CI tasks) and rank, where models that cannot be told
    apart share a rank. The sort order is unchanged: ranked first, then by overall score.
    """
    return _without_samples(_leaderboard(scope, dataset))


def get_last_run_leaderboard() -> list[dict[str, Any]]:
    """
    The leaderboard of the latest comparable run, whatever its dataset. It is the same
    board that scope "last" gives for that run's dataset.
    """
    with get_connection() as conn:
        row = conn.execute(
            f"SELECT dataset FROM runs WHERE {_COMPARABLE_RUN} ORDER BY id DESC LIMIT 1",
            {"scoring_version": SCORING_VERSION},
        ).fetchone()
    return get_leaderboard("last", row["dataset"]) if row else []


def _leaderboard(scope: Scope, dataset: str | None) -> list[dict[str, Any]]:
    """get_leaderboard, with each row's bootstrap means under _samples (for the allrounder)."""
    scope_sql, params = _scope_filter(scope, dataset)
    query = f"""
        WITH base AS (
            SELECT r.model_id, r.task_id, r.run_id, r.correctness_score, r.latency_ms,
                   runs.repetitions AS run_reps
            FROM results r
            JOIN runs ON runs.id = r.run_id
            WHERE r.status = 'ok' AND r.correctness_score IS NOT NULL {scope_sql}
        ),
        per_task AS (
            SELECT model_id, task_id,
                   AVG(correctness_score) AS avg_correctness,
                   AVG(latency_ms)        AS avg_latency
            FROM base
            GROUP BY model_id, task_id
        ),
        per_model AS (
            SELECT model_id,
                   AVG(avg_correctness) AS correctness,
                   AVG(avg_latency)     AS latency_ms
            FROM per_task
            GROUP BY model_id
        ),
        per_run_task AS (
            -- SQLite has no STDDEV; variance = E[x^2] - E[x]^2
            SELECT model_id,
                   AVG(correctness_score * correctness_score)
                       - AVG(correctness_score) * AVG(correctness_score) AS variance
            FROM base
            WHERE run_reps >= :min_reps
            GROUP BY model_id, run_id, task_id
            HAVING COUNT(*) >= 2
        ),
        consistency AS (
            SELECT model_id,
                   AVG(SQRT(MAX(variance, 0))) AS consistency_std,
                   COUNT(*)                    AS n_consistency_tasks
            FROM per_run_task
            GROUP BY model_id
        ),
        counts AS (
            SELECT r.model_id,
                   SUM(r.status = 'ok')          AS n_valid,
                   SUM(r.status = 'judge_error') AS n_judge_error,
                   COUNT(*)                      AS n_total
            FROM results r
            WHERE 1 = 1 {scope_sql}
            GROUP BY r.model_id
        )
        -- Driven by counts, not per_model: a model without a single valid result is
        -- still listed (unranked, no scores) instead of silently disappearing.
        SELECT m.id AS model_id, m.name, m.type,
               pm.correctness, pm.latency_ms,
               c.consistency_std,
               COALESCE(c.n_consistency_tasks, 0) AS n_consistency_tasks,
               cnt.n_valid, cnt.n_judge_error, cnt.n_total
        FROM counts cnt
        JOIN models m          ON m.id = cnt.model_id
        LEFT JOIN per_model pm ON pm.model_id = cnt.model_id
        LEFT JOIN consistency c ON c.model_id = cnt.model_id
    """
    with get_connection() as conn:
        rows = [dict(r) for r in conn.execute(query, {**params, "min_reps": MIN_REPS_FOR_CONSISTENCY})]

    for r in rows:
        r["overall_score"] = _overall_score(r)
        r["ranked"] = _has_enough_valid(r)
    _add_uncertainty(rows, scope, dataset)
    return _sort_ranked(rows)


def _task_scores(scope: Scope, dataset: str | None) -> list[dict[str, Any]]:
    """
    Per (model, task) of a board: the score averaged over runs and repetitions (the same
    unit as per_task in get_leaderboard) and the task's category. Tasks missing from the
    tasks table get an empty category, so they still count, as in the leaderboard.
    """
    scope_sql, params = _scope_filter(scope, dataset)
    query = f"""
        SELECT r.model_id, r.task_id, COALESCE(t.category, '') AS category,
               AVG(r.correctness_score) AS score
        FROM results r
        LEFT JOIN tasks t ON t.id = r.task_id
        WHERE r.status = 'ok' AND r.correctness_score IS NOT NULL {scope_sql}
        GROUP BY r.model_id, r.task_id
    """
    with get_connection() as conn:
        return [dict(r) for r in conn.execute(query, params)]


def _add_uncertainty(rows: list[dict[str, Any]], scope: Scope, dataset: str | None) -> None:
    """
    Add n_tasks, ci_low, ci_high, ci_rough and rank to every row (see stats.py), plus
    the private key _samples (bootstrap means, or None) that get_allrounder needs.
    Only ranked models take part in the ranking; the others keep rank None.
    """
    scores = _task_scores(scope, dataset)
    category = {s["task_id"]: s["category"] for s in scores}
    # Sorted, so the index sets do not depend on the order SQLite returns rows in.
    task_ids = sorted(category, key=lambda t: (category[t], t))
    column = {t: i for i, t in enumerate(task_ids)}
    row_of = {r["model_id"]: i for i, r in enumerate(rows)}

    matrix = np.full((len(rows), len(task_ids)), np.nan)
    for s in scores:
        if s["model_id"] in row_of:
            matrix[row_of[s["model_id"]], column[s["task_id"]]] = s["score"]

    board = stats.analyse_board(
        matrix, [category[t] for t in task_ids], [r["ranked"] for r in rows],
        seed=stats.board_seed(dataset),
    )
    for r, b in zip(rows, board):
        r["n_tasks"] = b["n_tasks"]
        r["ci_low"] = _round(b["ci_low"])
        r["ci_high"] = _round(b["ci_high"])
        r["ci_rough"] = b["ci_rough"]
        r["rank"] = b["rank"]
        r["_samples"] = b["samples"]


def _round(value: float | None) -> float | None:
    return round(value, 3) if value is not None else None


def _without_samples(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rows as the API returns them: without the bootstrap means (internal, not JSON)."""
    return [{k: v for k, v in r.items() if k != "_samples"} for r in rows]


def _has_enough_valid(row: dict[str, Any]) -> bool:
    """
    A model whose answers failed too often is listed but not ranked. Its average covers
    only the tasks that worked, which may be the easy ones (survivorship bias).
    Judge errors do not count against the model: the judge failed, not the model.
    """
    if row["correctness"] is None:
        return False
    judged = row["n_total"] - row["n_judge_error"]
    return judged > 0 and row["n_valid"] / judged >= MIN_VALID_SHARE


def _sort_ranked(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ranked models first, each group by overall score (models without a score last)."""
    return sorted(rows, key=lambda r: (not r["ranked"], r["overall_score"] is None, -(r["overall_score"] or 0.0)))


def get_model_detail(model_id: str, scope: Scope = "all", dataset: str | None = None) -> dict[str, Any]:
    """
    Per-category scores (ok rows only) and all individual results for one model,
    restricted to the same dataset and scope as the leaderboard.
    """
    scope_sql, params = _scope_filter(scope, dataset)
    params["model_id"] = model_id
    with get_connection() as conn:
        cat_rows = conn.execute(
            f"""SELECT t.category, ROUND(AVG(r.correctness_score), 3) AS avg_score
                FROM results r JOIN tasks t ON t.id = r.task_id
                WHERE r.model_id = :model_id AND r.status = 'ok' {scope_sql}
                GROUP BY t.category""",
            params,
        ).fetchall()

        task_rows = conn.execute(
            f"""SELECT r.task_id, t.category, t.prompt, t.reference_answer,
                       r.run_id, r.run_index, r.model_answer,
                       r.correctness_score, r.latency_ms,
                       r.status, r.error_message,
                       r.judge_correctness, r.judge_completeness, r.judge_clarity,
                       r.judge_reasoning, r.judge_model, r.judge_raw,
                       r.task_hash, t.scoring_method, t.tests
                FROM results r JOIN tasks t ON t.id = r.task_id
                WHERE r.model_id = :model_id {scope_sql}
                ORDER BY t.category, r.task_id, r.run_id, r.run_index""",
            params,
        ).fetchall()

    return {
        "model_id": model_id,
        "category_scores": [dict(r) for r in cat_rows],
        "task_results": [_with_task_changed(r) for r in task_rows],
    }


def _with_task_changed(row: sqlite3.Row) -> dict[str, Any]:
    """Result row as a dict, plus task_changed: the task was edited after the result was made.
    Results without a stored hash (old rows) count as unchanged."""
    result = dict(row)
    stored = result["task_hash"]
    result["task_changed"] = stored is not None and stored != task_hash(result)
    del result["scoring_method"]
    del result["tests"]  # only needed for the hash; the tasks page shows them
    return result


# ---------------------------------------------------------------------------
# Allrounder: all datasets with equal weight
# ---------------------------------------------------------------------------

def _datasets_with_results() -> list[str]:
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT DISTINCT runs.dataset FROM runs
               JOIN results ON results.run_id = runs.id ORDER BY runs.dataset"""
        ).fetchall()
    return [r["dataset"] for r in rows]


def get_allrounder() -> list[dict[str, Any]]:
    """
    How good a model is across datasets: the leaderboard of every dataset is computed
    on its own, then each model's values are averaged with equal weight per dataset.
    A dataset with many tasks does not outweigh one with few.

    It covers all comparable runs. A single run, the last one included, belongs to one
    dataset, so it has no allrounder.
    The overall score is the averaged correctness, as in the leaderboard. Consistency is
    averaged only if the model has it in every dataset. A model is ranked only if it has
    results in every dataset and enough valid results in each.

    Uncertainty: the b-th allrounder mean of a model is the average of its b-th
    per-dataset bootstrap means (each dataset keeps its own shared index sets, so the
    comparison stays paired); ci and rank come from these as in the leaderboard. A model
    gets them only if it has bootstrap means in every dataset (stats.MIN_TASKS_FOR_CI
    tasks each; pass/fail models have them too, Wilson only changes the shown range);
    otherwise ci and rank are None and it is
    listed in score order without a rank number. ci_rough is set if any dataset is rough.
    """
    boards = [rows for rows in (_leaderboard("all", d) for d in _datasets_with_results()) if rows]
    by_model: dict[str, list[dict[str, Any]]] = {}
    for rows in boards:
        for row in rows:
            by_model.setdefault(row["model_id"], []).append(row)

    def mean(values: list[float | None]) -> float | None:
        """Mean of the values that exist; None if there are none."""
        present = [v for v in values if v is not None]
        return sum(present) / len(present) if present else None

    def complete(rs: list[dict[str, Any]]) -> bool:
        return len(rs) == len(boards) and all(r["consistency_std"] is not None for r in rs)

    result = []
    samples: list[np.ndarray | None] = []
    for model_id, rs in by_model.items():
        stds = [r["consistency_std"] for r in rs]
        row = {
            "model_id": model_id,
            "name": rs[0]["name"],
            "type": rs[0]["type"],
            "correctness": mean([r["correctness"] for r in rs]),
            "latency_ms": mean([r["latency_ms"] for r in rs]),
            "consistency_std": mean(stds) if complete(rs) else None,
            "n_consistency_tasks": sum(r["n_consistency_tasks"] for r in rs),
            "n_valid": sum(r["n_valid"] for r in rs),
            "n_judge_error": sum(r["n_judge_error"] for r in rs),
            "n_total": sum(r["n_total"] for r in rs),
            "n_datasets": len(rs),
            "n_datasets_total": len(boards),
            "ranked": len(rs) == len(boards) and all(r["ranked"] for r in rs),
            "n_tasks": sum(r["n_tasks"] for r in rs),
            "ci_rough": any(r["ci_rough"] for r in rs),
        }
        row["overall_score"] = _overall_score(row)
        result.append(row)
        samples.append(_allrounder_samples(rs, len(boards)))

    uncertainty = stats.analyse_allrounder(samples, [r["ranked"] for r in result])
    for row, u in zip(result, uncertainty):
        row["ci_low"], row["ci_high"], row["rank"] = _round(u["ci_low"]), _round(u["ci_high"]), u["rank"]
        if row["ci_low"] is None:
            row["ci_rough"] = False
    return _sort_ranked(result)


def _allrounder_samples(rs: list[dict[str, Any]], n_boards: int) -> np.ndarray | None:
    """Equal-weight average of the per-dataset bootstrap means; None if any is missing."""
    per_dataset = [r["_samples"] for r in rs]
    if len(rs) < n_boards or any(s is None for s in per_dataset):
        return None
    return np.mean(np.stack(per_dataset), axis=0)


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
                  AND run_id IN (SELECT id FROM runs WHERE {_COMPARABLE_RUN})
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
                WHERE run_id IN (SELECT id FROM runs WHERE {_COMPARABLE_RUN} AND dataset = :dataset)
                GROUP BY task_id""",
            {"scoring_version": SCORING_VERSION, "dataset": dataset},
        ).fetchall()
    return {r["task_id"]: r["n_runs"] for r in rows}


def count_comparable_runs(dataset: str) -> int:
    """Number of comparable runs of `dataset`. Changes only when a run finishes."""
    with get_connection() as conn:
        row = conn.execute(
            f"SELECT COUNT(*) AS n FROM runs WHERE {_COMPARABLE_RUN} AND dataset = :dataset",
            {"scoring_version": SCORING_VERSION, "dataset": dataset},
        ).fetchone()
    return row["n"]


def _run_dict(row: sqlite3.Row) -> dict[str, Any]:
    """
    A run row as a dict, with generation_config decoded from JSON and `comparable`: whether
    the run counts in scope "all"/"last" (completed and scored with the current formulas,
    the same rule as _COMPARABLE_RUN). The UI uses it to explain why older runs are hidden.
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
                      r.task_id, t.category, t.prompt, t.reference_answer, t.scoring_method, t.tests,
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
        result = _with_task_changed(row)
        results.append(result)
    return results
