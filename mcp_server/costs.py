"""
Cost estimate of a planned run, from what earlier runs on the same dataset really cost.

OpenRouter reports the charged cost with every answer, and the backend stores it per result
(cost_usd for the model's answer, judge_cost_usd for the judge). A price list is not needed:
the history already holds the real price, the provider routing, and how long each model
answers. GET /costs returns that history as averages per model and task, from comparable
runs only (today's judge, scoring and generation settings, unedited tasks). Pure functions.

Per model and task of the plan:
  1. the model's average cost on that task;
  2. else the model's average over the other tasks of the dataset, counted as estimated;
  3. else unknown. A local model costs nothing.
The judge works the same way, averaged over all models' answers to a task.
"""

from typing import Any

NOTE = (
    "Estimate from the costs of earlier comparable runs on this dataset. Expect the real cost "
    "to differ by about 10 %: the judge's answers vary in length. It is further off when "
    "OpenRouter prices have changed since."
)


def _weighted(rows: list[tuple[float, int]]) -> float | None:
    """Mean of averages, each weighted by its number of results."""
    total = sum(n for _, n in rows)
    return sum(value * n for value, n in rows) / total if total else None


def _per_task(task_ids: list[str], known: dict[str, tuple[float, int]]) -> tuple[float | None, int]:
    """Sum of the average cost per task, and how many tasks fell back to the overall average."""
    overall = _weighted(list(known.values()))
    if overall is None:
        return None, 0
    total, fallbacks = 0.0, 0
    for task_id in task_ids:
        if task_id in known:
            total += known[task_id][0]
        else:
            total += overall
            fallbacks += 1
    return total, fallbacks


def _basis(fallbacks: int) -> str:
    return "earlier results" if not fallbacks else f"earlier results, {fallbacks} task(s) estimated"


def estimate(plan: dict[str, Any], history: list[dict[str, Any]]) -> dict[str, Any]:
    """
    plan:    the answer of GET /run/plan (models, task_ids, repetitions, judge_calls)
    history: the answer of GET /costs for the plan's dataset
    """
    task_ids, reps = plan["task_ids"], plan["repetitions"]

    model_costs: dict[str, dict[str, tuple[float, int]]] = {}
    judge_by_task: dict[str, list[tuple[float, int]]] = {}
    for row in history:
        if row["avg_cost_usd"] is not None and row["n_cost"]:
            model_costs.setdefault(row["model_id"], {})[row["task_id"]] = (row["avg_cost_usd"], row["n_cost"])
        judge_by_task.setdefault(row["task_id"], []).append((row["avg_judge_cost_usd"], row["n"]))

    models, unknown, total = [], [], 0.0
    for model in plan["models"]:
        model_id = model["model_id"]
        if model["type"] == "local":
            models.append({"model_id": model_id, "cost_usd": 0.0, "basis": "local model, no cost"})
            continue
        per_run, fallbacks = _per_task(task_ids, model_costs.get(model_id, {}))
        if per_run is None:
            unknown.append(model_id)
            models.append({"model_id": model_id, "cost_usd": None, "basis": "unknown: no earlier results"})
            continue
        total += per_run * reps
        models.append({"model_id": model_id, "cost_usd": round(per_run * reps, 4), "basis": _basis(fallbacks)})

    judge: dict[str, Any] = {"cost_usd": None, "basis": "no judge calls planned"}
    if plan.get("judge_calls") or plan.get("max_extraction_calls"):
        judge_known = {task: (_weighted(rows), sum(n for _, n in rows)) for task, rows in judge_by_task.items()}
        per_answer, fallbacks = _per_task(task_ids, judge_known)
        if per_answer is None:
            judge = {"cost_usd": None, "basis": "unknown: no earlier results"}
        else:
            cost = per_answer * len(plan["models"]) * reps
            total += cost
            judge = {"cost_usd": round(cost, 4), "basis": _basis(fallbacks)}

    complete = not unknown and not judge["basis"].startswith("unknown")
    return {
        "total_usd": round(total, 4),
        "complete": complete,
        "unknown_models": unknown,
        "models": models,
        "judge": judge,
        "note": NOTE if complete else NOTE + " The total leaves out what is unknown.",
    }
