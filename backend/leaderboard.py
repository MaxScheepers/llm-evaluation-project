"""
Aggregation of the stored results: the leaderboard of a dataset, the model detail and the
allrounder over all datasets. Reads only; database.py owns the schema and all writes.
"""

from statistics import median
from typing import Any, Literal

import numpy as np

import database as db
import stats
from scoring import FORMAT_FAILURES

# Consistency (std across repetitions) is only meaningful with enough repetitions.
MIN_REPS_FOR_CONSISTENCY = 3

# The failure types that count as "not in the requested format", as an SQL list.
_FORMAT_FAILURES_SQL = ", ".join(f"'{f}'" for f in FORMAT_FAILURES)

# Share of a model's results that must be valid (status 'ok') for it to be ranked.
MIN_VALID_SHARE = 0.9
# Max share of a model's results the judge failed on for it to be ranked. Judge errors are
# left out of the score, and they cluster on answers that are hard to grade (long, cut off,
# unusual), so too many of them would flatter the model.
MAX_JUDGE_ERROR_SHARE = 0.1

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

    In every scope only models of the current configuration count (db.MODEL_IS_ACTIVE):
    a model that left config.py would otherwise narrow the shared basis of all others.
    """
    sql = f" AND {db.MODEL_IS_ACTIVE}"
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


def get_leaderboard(scope: Scope = "all", dataset: str | None = None) -> list[dict[str, Any]]:
    """
    Aggregate per-model stats from rows with status='ok' only, for one dataset
    (None = all datasets pooled; get_allrounder weights datasets equally instead).

    scope="all":  all runs together. scope="last": the latest completed run.
    scope=<int>:  exactly that run.

    A task's runs and repetitions are averaged first. quality_score is the mean of the
    category means over the tasks all ranked models have (see stats.analyse_board);
    shared_basis is False if a model had to be scored on other tasks. n_tasks counts the
    model's tasks, n_tasks_board all tasks of the board, n_tasks_scored those in the score.
    format_rate (rule-scored tasks: share of answers in the requested format) and
    cost_per_1000_usd (cloud models; None if the cost is unknown) use the same tasks.
    latency_ms is the median over the model's tasks. Consistency is the std across
    repetitions within one run, and only for runs with >= MIN_REPS_FOR_CONSISTENCY
    repetitions and tasks with >= 2 valid repetitions; otherwise it is None. Neither
    latency, consistency nor cost is part of the score.

    ci_low/ci_high are a 95% bootstrap interval (None below stats.MIN_TASKS_FOR_CI tasks),
    rank comes from paired permutation tests: models that cannot be told apart share a
    rank. Ranked models come first, each group sorted by quality_score.
    breakdown is the mean per category over the same tasks as quality_score.
    """
    return _without_private(_leaderboard(scope, dataset))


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
    """get_leaderboard, with each row's bootstrap means under _samples and its scored tasks
    under _tasks (for the allrounder)."""
    scope_sql, params = _scope_filter(scope, dataset)
    query = f"""
        WITH base AS (
            SELECT r.model_id, r.task_id, r.run_id, r.correctness_score,
                   runs.repetitions AS run_reps
            FROM results r
            JOIN runs ON runs.id = r.run_id
            WHERE r.status = 'ok' AND r.correctness_score IS NOT NULL {scope_sql}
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
        -- Driven by counts: a model without a single valid result is still listed
        -- (unranked, no scores) instead of silently disappearing.
        SELECT m.id AS model_id, m.name, m.type,
               c.consistency_std,
               COALESCE(c.n_consistency_tasks, 0) AS n_consistency_tasks,
               cnt.n_valid, cnt.n_judge_error, cnt.n_total
        FROM counts cnt
        JOIN models m          ON m.id = cnt.model_id
        LEFT JOIN consistency c ON c.model_id = cnt.model_id
    """
    with db.get_connection() as conn:
        rows = [dict(r) for r in conn.execute(query, {**params, "min_reps": MIN_REPS_FOR_CONSISTENCY})]

    scores = _task_scores(scope, dataset)
    latencies = _median_latencies(scores)
    for r in rows:
        r["latency_ms"] = latencies.get(r["model_id"])
        r["ranked"] = _has_enough_valid(r)
    _add_scores(rows, scores, dataset)
    return _sort_ranked(rows)


def _task_scores(scope: Scope, dataset: str | None) -> list[dict[str, Any]]:
    """
    Per (model, task) of a board: score, latency, cost and format share averaged over runs
    and repetitions, and the task's category. format_ok is None for tasks without a
    required format and for runs of older scoring versions, which did not record it.
    Tasks missing from the tasks table get an empty category, so they still count.
    """
    scope_sql, params = _scope_filter(scope, dataset)
    query = f"""
        SELECT r.model_id, r.task_id, COALESCE(t.category, '') AS category,
               AVG(r.correctness_score) AS score, AVG(r.latency_ms) AS latency_ms,
               AVG(r.cost_usd) AS cost_usd,
               AVG(CASE WHEN t.scoring_method IN ('final_answer', 'label_match')
                             AND runs.scoring_version = :scoring_version
                        THEN COALESCE(json_extract(r.score_details, '$.failure_type'), '')
                             NOT IN ({_FORMAT_FAILURES_SQL})
                   END) AS format_ok
        FROM results r
        JOIN runs ON runs.id = r.run_id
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


def _add_scores(rows: list[dict[str, Any]], scores: list[dict[str, Any]], dataset: str | None) -> None:
    """
    Add quality score, coverage, format rate, cost, interval and rank to every row (see
    stats.py), plus the private keys that get_allrounder needs. Only ranked models take
    part in the ranking; the others keep rank None.
    """
    category = {s["task_id"]: s["category"] for s in scores}
    # Sorted, so the index sets do not depend on the order SQLite returns rows in.
    task_ids = sorted(category, key=lambda t: (category[t], t))
    categories = np.array([category[t] for t in task_ids])
    column = {t: i for i, t in enumerate(task_ids)}
    row_of = {r["model_id"]: i for i, r in enumerate(rows)}

    def matrix(key: str) -> np.ndarray:
        values = np.full((len(rows), len(task_ids)), np.nan)
        for s in scores:
            if s["model_id"] in row_of and s[key] is not None:
                values[row_of[s["model_id"]], column[s["task_id"]]] = s[key]
        return values

    quality, formats, costs = matrix("score"), matrix("format_ok"), matrix("cost_usd")
    board = stats.analyse_board(quality, categories, [r["ranked"] for r in rows], seed=stats.board_seed(dataset))
    for i, (r, b) in enumerate(zip(rows, board)):
        used = ~np.isnan(b["values"])
        r["quality_score"] = _round(b["score"])
        r["n_tasks"] = b["n_tasks"]
        r["n_tasks_board"] = len(task_ids)
        r["n_tasks_scored"] = b["n_scored"]
        r["shared_basis"] = b["on_basis"]
        with_format = formats[i][used & ~np.isnan(formats[i])]
        r["format_rate"] = _round(float(with_format.mean())) if len(with_format) else None
        # Every scored task needs a known cost, else the figure would cover other tasks.
        known = r["type"] == "cloud" and used.any() and not np.isnan(costs[i][used]).any()
        r["cost_per_1000_usd"] = (
            round(float(stats.category_mean(costs[i][used], categories[used])) * 1000, 4) if known else None
        )
        r["ci_low"], r["ci_high"], r["rank"] = _round(b["ci_low"]), _round(b["ci_high"]), b["rank"]
        r["breakdown"] = _category_means(b["values"], categories)
        r["_samples"] = b["samples"]
        r["_tasks"] = (b["values"], categories)


def _category_means(values: np.ndarray, categories: np.ndarray) -> dict[str, float]:
    """Mean per category over the tasks in the model's score; categories without one are left out."""
    means = {}
    for category in sorted(set(categories.tolist())):
        scored = values[(categories == category) & ~np.isnan(values)]
        if len(scored):
            means[category] = round(float(scored.mean()), 3)
    return means


def _round(value: float | None) -> float | None:
    return round(value, 3) if value is not None else None


def _without_private(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rows as the API returns them: without the internal keys (not JSON)."""
    return [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]


def _has_enough_valid(row: dict[str, Any]) -> bool:
    """
    A model whose answers failed too often is listed but not ranked. Its average covers
    only the tasks that worked, which may be the easy ones (survivorship bias).
    Judge errors do not count as the model's own failures (the judge failed, not the
    model), but more than MAX_JUDGE_ERROR_SHARE of them also cost the rank: the answers
    left out are likely the hard-to-grade ones.
    """
    if not row["n_valid"]:
        return False
    if row["n_judge_error"] / row["n_total"] > MAX_JUDGE_ERROR_SHARE:
        return False
    judged = row["n_total"] - row["n_judge_error"]
    return judged > 0 and row["n_valid"] / judged >= MIN_VALID_SHARE


def _sort_ranked(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ranked models first, each group by quality score (models without a score last)."""
    return sorted(rows, key=lambda r: (not r["ranked"], r["quality_score"] is None, -(r["quality_score"] or 0.0)))


def get_model_detail(model_id: str, scope: Scope = "all", dataset: str | None = None) -> dict[str, Any]:
    """
    Per-category scores (ok rows only, each task's runs and repetitions averaged first, as
    in the leaderboard) over all of the model's tasks, and all its individual results,
    restricted to the same dataset and scope as the leaderboard.
    """
    scope_sql, params = _scope_filter(scope, dataset)
    params["model_id"] = model_id
    with db.get_connection() as conn:
        cat_rows = conn.execute(
            f"""SELECT category, ROUND(AVG(task_score), 3) AS avg_score
                FROM (SELECT t.category, AVG(r.correctness_score) AS task_score
                      FROM results r JOIN tasks t ON t.id = r.task_id
                      WHERE r.model_id = :model_id AND r.status = 'ok' {scope_sql}
                      GROUP BY t.category, r.task_id)
                GROUP BY category""",
            params,
        ).fetchall()

        task_rows = conn.execute(
            f"""SELECT r.task_id, t.category, t.prompt, t.reference_answer,
                       r.run_id, r.run_index, r.model_answer,
                       r.correctness_score AS quality_score, r.latency_ms,
                       r.prompt_tokens, r.completion_tokens, r.cost_usd, r.judge_cost_usd,
                       r.status, r.error_message, r.score_details, r.finish_reason,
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
    breakdown holds the model's quality score per dataset.
    Consistency and cost are averaged only if the model has them in every dataset. A model
    is ranked only if it has results in every dataset and enough valid results in each.

    Uncertainty: the b-th allrounder mean of a model is the average of its b-th
    per-dataset bootstrap means; the ranks come from paired permutation tests over the
    tasks of all datasets, each dataset weighted equally. A model gets them only if it has
    bootstrap means in every dataset (stats.MIN_TASKS_FOR_CI tasks each); otherwise ci and
    rank are None and it is listed in score order without a rank number.
    """
    named = [(d, rows) for d, rows in ((d, _leaderboard("all", d)) for d in _datasets_with_results()) if rows]
    boards = [rows for _, rows in named]
    by_model: dict[str, list[dict[str, Any]]] = {}
    breakdowns: dict[str, dict[str, float]] = {}
    for dataset, rows in named:
        for row in rows:
            by_model.setdefault(row["model_id"], []).append(row)
            if row["quality_score"] is not None:
                breakdowns.setdefault(row["model_id"], {})[dataset] = row["quality_score"]

    def mean(values: list[float | None]) -> float | None:
        """Mean of the values that exist; None if there are none."""
        present = [v for v in values if v is not None]
        return sum(present) / len(present) if present else None

    def complete(rs: list[dict[str, Any]], key: str) -> float | None:
        """Mean over the datasets, only if every dataset has a value."""
        values = [r[key] for r in rs]
        return mean(values) if len(rs) == len(boards) and None not in values else None

    result, samples, tasks = [], [], []
    for model_id, rs in by_model.items():
        row = {
            "model_id": model_id,
            "name": rs[0]["name"],
            "type": rs[0]["type"],
            "quality_score": _round(mean([r["quality_score"] for r in rs])),
            "format_rate": _round(mean([r["format_rate"] for r in rs])),
            "cost_per_1000_usd": complete(rs, "cost_per_1000_usd"),
            "latency_ms": mean([r["latency_ms"] for r in rs]),
            "consistency_std": complete(rs, "consistency_std"),
            "n_consistency_tasks": sum(r["n_consistency_tasks"] for r in rs),
            "n_valid": sum(r["n_valid"] for r in rs),
            "n_judge_error": sum(r["n_judge_error"] for r in rs),
            "n_total": sum(r["n_total"] for r in rs),
            "n_datasets": len(rs),
            "n_datasets_total": len(boards),
            "ranked": len(rs) == len(boards) and all(r["ranked"] for r in rs),
            "n_tasks": sum(r["n_tasks"] for r in rs),
            "n_tasks_board": sum(board[0]["n_tasks_board"] for board in boards),
            "n_tasks_scored": sum(r["n_tasks_scored"] for r in rs),
            "shared_basis": all(r["shared_basis"] for r in rs),
            # Per dataset, not per category: datasets can share category names.
            "breakdown": breakdowns.get(model_id, {}),
        }
        result.append(row)
        samples.append(_allrounder_samples(rs, len(boards)))
        # In board order for every model, so that pairs line up dataset by dataset.
        tasks.append([r["_tasks"] for r in rs] if len(rs) == len(boards) else None)

    uncertainty = stats.analyse_allrounder(samples, [r["ranked"] and r["shared_basis"] for r in result], tasks)
    for row, u in zip(result, uncertainty):
        row["ci_low"], row["ci_high"], row["rank"] = _round(u["ci_low"]), _round(u["ci_high"]), u["rank"]
    return _sort_ranked(result)


def _allrounder_samples(rs: list[dict[str, Any]], n_boards: int) -> np.ndarray | None:
    """Equal-weight average of the per-dataset bootstrap means; None if any is missing."""
    per_dataset = [r["_samples"] for r in rs]
    if len(rs) < n_boards or any(s is None for s in per_dataset):
        return None
    return np.mean(np.stack(per_dataset), axis=0)
