"""
Cost estimate of a planned run, from what earlier runs on the same dataset really cost.

OpenRouter reports the charged cost with every answer, and the backend stores it per result
(cost_usd for the model's answer, judge_cost_usd for the judge). A price list is not needed:
the history already holds the real price, the provider routing, and how long each model
answers. Pure functions, no I/O.

Per model and task of the plan:
  1. the average cost of that model on that task, if the task is unchanged since;
  2. else the model's average over the other tasks of the dataset, counted as estimated;
  3. else unknown. A local model costs nothing.
The judge works the same way, averaged over all models' answers to a task.
"""

from collections import defaultdict
from statistics import mean
from typing import Any

NOTE = (
    "Estimate from the costs of earlier runs on this dataset. Expect the real cost to differ "
    "by about 10 %: the judge's answers vary in length. It is further off when OpenRouter "
    "prices, the judge model or the tasks have changed since."
)


def _usable(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # A changed task has a different prompt, so its old cost says little.
    return [r for r in results if not r.get("task_changed")]


def _model_costs(results: list[dict[str, Any]]) -> dict[str, dict[str, list[float]]]:
    """model_id -> task_id -> costs of the model's answers."""
    costs: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in results:
        if r.get("cost_usd") is not None:
            costs[r["model_id"]][r["task_id"]].append(r["cost_usd"])
    return costs


def _judge_costs(results: list[dict[str, Any]]) -> dict[str, list[float]]:
    """task_id -> judge cost per answer. No judge cost means no judge call: 0."""
    costs: dict[str, list[float]] = defaultdict(list)
    for r in results:
        costs[r["task_id"]].append(r.get("judge_cost_usd") or 0.0)
    return costs


def _per_task(task_ids: list[str], known: dict[str, list[float]]) -> tuple[float | None, int]:
    """Sum of the average cost per task, and how many tasks fell back to the overall average."""
    if not known:
        return None, 0
    overall = mean(c for costs in known.values() for c in costs)
    total, fallbacks = 0.0, 0
    for task_id in task_ids:
        if known.get(task_id):
            total += mean(known[task_id])
        else:
            total += overall
            fallbacks += 1
    return total, fallbacks


def estimate(plan: dict[str, Any], history: list[dict[str, Any]]) -> dict[str, Any]:
    """
    plan:    the answer of GET /run/plan (models, task_ids, repetitions, judge_calls)
    history: single results of earlier runs on the plan's dataset
    """
    results = _usable(history)
    model_costs = _model_costs(results)
    task_ids, reps = plan["task_ids"], plan["repetitions"]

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
        cost = per_run * reps
        total += cost
        basis = "earlier results" if not fallbacks else f"earlier results, {fallbacks} task(s) estimated"
        models.append({"model_id": model_id, "cost_usd": round(cost, 4), "basis": basis})

    judge: dict[str, Any] = {"cost_usd": None, "basis": "no judge calls planned"}
    if plan.get("judge_calls") or plan.get("max_extraction_calls"):
        per_answer, fallbacks = _per_task(task_ids, _judge_costs(results))
        if per_answer is None:
            judge = {"cost_usd": None, "basis": "unknown: no earlier results"}
        else:
            cost = per_answer * len(plan["models"]) * reps
            total += cost
            basis = "earlier results" if not fallbacks else f"earlier results, {fallbacks} task(s) estimated"
            judge = {"cost_usd": round(cost, 4), "basis": basis}

    complete = not unknown and not judge["basis"].startswith("unknown")
    return {
        "total_usd": round(total, 4),
        "complete": complete,
        "unknown_models": unknown,
        "models": models,
        "judge": judge,
        "note": NOTE if complete else NOTE + " The total leaves out what is unknown.",
    }
