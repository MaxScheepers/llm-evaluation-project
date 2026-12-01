"""
Aggregation of the stored results: the leaderboard of a dataset, the model detail and the
allrounder over all datasets. Reads only; database.py owns the schema and all writes.
"""

from statistics import median
from typing import Any, Literal

import numpy as np

import database as db
import stats

# Consistency (std across repetitions) is only meaningful with enough repetitions.
MIN_REPS_FOR_CONSISTENCY = 3

# Share of a model's results that must be valid (status 'ok') for it to be ranked.
MIN_VALID_SHARE = 0.9

# "all": every comparable run together.  "last": the newest comparable run.
# An int: exactly that run, comparable or not.
Scope = Literal["all", "last"] | int


def _run_filter(scope: Scope, dataset: str | None = None) -> tuple[str, dict[str, Any]]:
    """
    SQL fragment (results alias r) and named parameters that restrict results to the runs
    of a dataset and a scope. The fragment is never built from user text; values go in as
    parameters.

    Scope "all" is every completed run. Scope "last" is exactly one run: the latest
    completed one of the dataset, or, without a dataset, the latest of all. Both count
    only runs scored with the current formulas (SCORING_VERSION): scores of different
    versions are on different scales. A run id selects that run whatever its status and
    version, so an old or failed run can still be inspected.
    """
    sql = ""
    params = db.comparable_params()
    if dataset is not None:
        sql += " AND r.run_id IN (SELECT id FROM runs WHERE dataset = :dataset)"
        params["dataset"] = dataset

    if scope == "all":
        # Only finished runs: a failed or still running run would mix half a run into the stats.
        sql += f" AND r.run_id IN (SELECT id FROM runs WHERE {db.COMPARABLE_RUN})"
    elif scope == "last":
        if dataset is not None:
            sql += f" AND r.run_id = (SELECT MAX(id) FROM runs WHERE {db.COMPARABLE_RUN} AND dataset = :dataset)"
        else:
            sql += f" AND r.run_id = (SELECT MAX(id) FROM runs WHERE {db.COMPARABLE_RUN})"
    elif isinstance(scope, int) and not isinstance(scope, bool):
        sql += " AND r.run_id = :scope_run"
        params["scope_run"] = scope
    else:
        raise ValueError(f"Unknown scope: {scope!r}")
    return sql, params


def _scope_filter(scope: Scope, dataset: str | None = None) -> tuple[str, dict[str, Any]]:
    """
    The one filter behind every board and model page: the runs of the scope (_run_filter)
    and, for "all" and "last", only results made for the current version of their task and,
    for judged tasks, by the current judge. A single run shows everything it holds.
    """
    sql, params = _run_filter(scope, dataset)
    if scope in ("all", "last"):
        sql += f" AND {db.COMPARABLE_RESULT}"
    return sql, params


def get_excluded_results(scope: Scope = "all", dataset: str | None = None) -> dict[str, int]:
    """
    How many results of the runs in scope are left out of the statistics, by reason:
    task_changed (task edited or removed) and, among the rest, judge_changed (another
    judge model or prompt). Zero for a single run, which leaves nothing out.
    """
    if scope not in ("all", "last"):
        return {"task_changed": 0, "judge_changed": 0}
    sql, params = _run_filter(scope, dataset)
    with db.get_connection() as conn:
        row = conn.execute(
            f"""SELECT COALESCE(SUM(NOT {db.TASK_IS_CURRENT}), 0) AS task_changed,
                       COALESCE(SUM({db.TASK_IS_CURRENT} AND NOT {db.JUDGE_IS_CURRENT}), 0) AS judge_changed
                FROM results r
                WHERE 1 = 1 {sql}""",
            params,
        ).fetchone()
    return dict(row)


def _overall_score(row: dict[str, Any]) -> float | None:
    """
    The overall score is the correctness (None for a model without any valid result).

    Consistency is reported but not scored: every model runs with temperature 0 and a
    fixed seed (config.GENERATION_CONFIG), so its std is close to 0 for all of them and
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
    Correctness is the mean over tasks. latency_ms is the median over tasks. In both, a
    task's runs and repetitions are averaged first. Consistency is the std across
    repetitions within one run, and only for runs with >= MIN_REPS_FOR_CONSISTENCY
    repetitions and tasks with >= 2 valid repetitions; otherwise it is None.
    The overall score is the correctness (see _overall_score).

    Each row also carries its uncertainty (see stats.py): n_tasks, a 95% bootstrap
    interval ci_low/ci_high (None below stats.MIN_TASKS_FOR_CI tasks) and rank, where
    models that cannot be told apart share a rank. The sort order is unchanged: ranked first, then by overall score.
    """
    return _without_samples(_leaderboard(scope, dataset))


def get_last_run_leaderboard() -> list[dict[str, Any]]:
    """
    The leaderboard of the latest comparable run, whatever its dataset. It is the same
    board that scope "last" gives for that run's dataset.
    """
    with db.get_connection() as conn:
        row = conn.execute(
            f"SELECT dataset FROM runs WHERE {db.COMPARABLE_RUN} ORDER BY id DESC LIMIT 1",
            db.comparable_params(),
        ).fetchone()
    return get_leaderboard("last", row["dataset"]) if row else []


def _leaderboard(scope: Scope, dataset: str | None) -> list[dict[str, Any]]:
    """get_leaderboard, with each row's bootstrap means under _samples (for the allrounder)."""
    scope_sql, params = _scope_filter(scope, dataset)
    query = f"""
        WITH base AS (
            SELECT r.model_id, r.task_id, r.run_id, r.correctness_score,
                   runs.repetitions AS run_reps
            FROM results r
            JOIN runs ON runs.id = r.run_id
            WHERE r.status = 'ok' AND r.correctness_score IS NOT NULL {scope_sql}
        ),
        per_task AS (
            SELECT model_id, task_id,
                   AVG(correctness_score) AS avg_correctness
            FROM base
            GROUP BY model_id, task_id
        ),
        per_model AS (
            SELECT model_id,
                   AVG(avg_correctness) AS correctness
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
               pm.correctness,
               c.consistency_std,
               COALESCE(c.n_consistency_tasks, 0) AS n_consistency_tasks,
               cnt.n_valid, cnt.n_judge_error, cnt.n_total
        FROM counts cnt
        JOIN models m          ON m.id = cnt.model_id
        LEFT JOIN per_model pm ON pm.model_id = cnt.model_id
        LEFT JOIN consistency c ON c.model_id = cnt.model_id
    """
    with db.get_connection() as conn:
        rows = [dict(r) for r in conn.execute(query, {**params, "min_reps": MIN_REPS_FOR_CONSISTENCY})]

    scores = _task_scores(scope, dataset)
    latencies = _median_latencies(scores)
    for r in rows:
        r["latency_ms"] = latencies.get(r["model_id"])
        r["overall_score"] = _overall_score(r)
        r["ranked"] = _has_enough_valid(r)
    _add_uncertainty(rows, scores, dataset)
    return _sort_ranked(rows)


def _task_scores(scope: Scope, dataset: str | None) -> list[dict[str, Any]]:
    """
    Per (model, task) of a board: score and latency averaged over runs and repetitions
    (the same unit as per_task in get_leaderboard) and the task's category. Tasks missing
    from the tasks table get an empty category, so they still count, as in the leaderboard.
    """
    scope_sql, params = _scope_filter(scope, dataset)
    query = f"""
        SELECT r.model_id, r.task_id, COALESCE(t.category, '') AS category,
               AVG(r.correctness_score) AS score, AVG(r.latency_ms) AS latency_ms
        FROM results r
        LEFT JOIN tasks t ON t.id = r.task_id
        WHERE r.status = 'ok' AND r.correctness_score IS NOT NULL {scope_sql}
        GROUP BY r.model_id, r.task_id
    """
    with db.get_connection() as conn:
        return [dict(r) for r in conn.execute(query, params)]


def _median_latencies(scores: list[dict[str, Any]]) -> dict[str, float]:
    """
    Per model the median over its tasks, so that a few very slow calls (model loading, a
    stalled request) do not decide the value. SQLite has no median.
    """
    per_model: dict[str, list[float]] = {}
    for s in scores:
        if s["latency_ms"] is not None:
            per_model.setdefault(s["model_id"], []).append(s["latency_ms"])
    return {model_id: median(values) for model_id, values in per_model.items()}


def _add_uncertainty(rows: list[dict[str, Any]], scores: list[dict[str, Any]], dataset: str | None) -> None:
    """
    Add n_tasks, ci_low, ci_high and rank to every row (see stats.py), plus
    the private key _samples (bootstrap means, or None) that get_allrounder needs.
    Only ranked models take part in the ranking; the others keep rank None.
    """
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
    with db.get_connection() as conn:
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
                       r.status, r.error_message, r.score_details, r.finish_reason,
                       r.judge_clarity,
                       r.judge_reasoning, r.judge_model, r.judge_raw,
                       r.task_hash, t.scoring_method, t.tests, t.rubric
                FROM results r JOIN tasks t ON t.id = r.task_id
                WHERE r.model_id = :model_id {scope_sql}
                ORDER BY t.category, r.task_id, r.run_id, r.run_index""",
            params,
        ).fetchall()

    return {
        "model_id": model_id,
        "category_scores": [dict(r) for r in cat_rows],
        "task_results": [db.result_dict(r) for r in task_rows],
    }


# ---------------------------------------------------------------------------
# Allrounder: all datasets with equal weight
# ---------------------------------------------------------------------------

def _datasets_with_results() -> list[str]:
    with db.get_connection() as conn:
        rows = conn.execute(
            """SELECT DISTINCT runs.dataset FROM runs
               JOIN results ON results.run_id = runs.id ORDER BY runs.dataset"""
        ).fetchall()
    return [r["dataset"] for r in rows]


def get_allrounder() -> list[dict[str, Any]]:
    """
    How good a model is across datasets: the leaderboard of every dataset is computed
    on its own, then each model's values are averaged with equal weight per dataset
    (latency_ms is thus the mean of the per-dataset medians).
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
    listed in score order without a rank number.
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
        }
        row["overall_score"] = _overall_score(row)
        result.append(row)
        samples.append(_allrounder_samples(rs, len(boards)))

    uncertainty = stats.analyse_allrounder(samples, [r["ranked"] for r in result])
    for row, u in zip(result, uncertainty):
        row["ci_low"], row["ci_high"], row["rank"] = _round(u["ci_low"]), _round(u["ci_high"]), u["rank"]
    return _sort_ranked(result)


def _allrounder_samples(rs: list[dict[str, Any]], n_boards: int) -> np.ndarray | None:
    """Equal-weight average of the per-dataset bootstrap means; None if any is missing."""
    per_dataset = [r["_samples"] for r in rs]
    if len(rs) < n_boards or any(s is None for s in per_dataset):
        return None
    return np.mean(np.stack(per_dataset), axis=0)
