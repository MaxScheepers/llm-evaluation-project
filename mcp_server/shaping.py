"""
Make backend answers fit a model's context window. Pure functions, no I/O.

Some answers are megabytes: one run holds every answer with the judge's raw output
(GET /runs/4 is 2.3 MB). The tools therefore give an overview first and details on request:
long texts are cut, heavy fields are left out, and result lists come in pages.
"""

from collections import defaultdict
from statistics import mean
from typing import Any

PREVIEW_CHARS = 200
ANSWER_CHARS = 500

# Fields of a single result that only matter when looking at one answer closely.
DETAIL_FIELDS = ("prompt", "reference_answer", "judge_raw", "judge_checks", "judge_reasoning", "unit_tests")


def cut(text: str | None, limit: int) -> str | None:
    """The text, shortened to `limit` characters with a marker that says how much is missing."""
    if text is None or len(text) <= limit:
        return text
    return f"{text[:limit]}… [{len(text) - limit} more characters]"


def compact_task(task: dict[str, Any]) -> dict[str, Any]:
    """A task without its reference answer and criteria, the prompt cut to a preview."""
    return {
        "id": task["id"],
        "dataset": task["dataset"],
        "category": task["category"],
        "scoring_method": task["scoring_method"],
        "prompt_preview": cut(task["prompt"], PREVIEW_CHARS),
        "n_valid": task.get("n_valid"),
        "avg_score": task.get("avg_score"),
    }


def compact_result(result: dict[str, Any]) -> dict[str, Any]:
    """A single result without the task text and judge output, the answer cut."""
    shaped = {k: v for k, v in result.items() if k not in DETAIL_FIELDS}
    shaped["model_answer"] = cut(result.get("model_answer"), ANSWER_CHARS)
    return shaped


def _avg(values: list[float]) -> float | None:
    return round(mean(values), 3) if values else None


def summarize_by(results: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    """Per value of `key` (model or task): count, average score, failures and cost."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        groups[result[key]].append(result)
    summary = []
    for value, rows in sorted(groups.items()):
        scores = [r["quality_score"] for r in rows if r.get("quality_score") is not None]
        costs = [r["cost_usd"] for r in rows if r.get("cost_usd") is not None]
        summary.append({
            key: value,
            "n_results": len(rows),
            "avg_quality_score": _avg(scores),
            "n_not_ok": sum(1 for r in rows if r.get("status") != "ok"),
            "n_format_failures": sum(1 for r in rows if r.get("failure_type")),
            "cost_usd": round(sum(costs), 6) if costs else None,
        })
    return summary


def model_detail(detail: dict[str, Any]) -> dict[str, Any]:
    """Category scores plus one line per task instead of every single answer."""
    task_results = detail["task_results"]
    per_task = summarize_by(task_results, "task_id")
    categories = {r["task_id"]: r["category"] for r in task_results}
    for row in per_task:
        row["category"] = categories[row["task_id"]]
    return {
        "model_id": detail["model_id"],
        "category_scores": detail["category_scores"],
        "n_results": len(task_results),
        "tasks": per_task,
    }


def run_page(
    detail: dict[str, Any],
    *,
    model_id: str | None,
    task_id: str | None,
    status: str | None,
    limit: int,
    offset: int,
    details: bool,
) -> dict[str, Any]:
    """Run metadata, a summary per model, and one page of the filtered results."""
    results = detail["results"]
    selected = [
        r for r in results
        if (model_id is None or r["model_id"] == model_id)
        and (task_id is None or r["task_id"] == task_id)
        and (status is None or r["status"] == status)
    ]
    page = selected[offset:offset + limit]
    return {
        "run": detail["run"],
        "models": summarize_by(results, "model_id"),
        "n_results": len(results),
        "n_matching": len(selected),
        "offset": offset,
        "results": page if details else [compact_result(r) for r in page],
        "next_offset": offset + limit if offset + limit < len(selected) else None,
    }
