"""
FastAPI application for the LLM Evaluation Framework.

Endpoints:
  GET  /models              — list registered models
  GET  /datasets            — list task datasets
  GET  /tasks               — tasks (optionally of one dataset) with average scores
  POST /run                 — trigger a full evaluation run on one dataset (background task)
  GET  /run/plan            — what a run would do
  POST /run/cancel          — cancel the currently running evaluation
  DELETE /results           — delete all results and runs
  GET  /results             — leaderboard of one dataset, or the allrounder over all datasets
  GET  /excluded-results    — how many results the leaderboard leaves out, and why
  GET  /results/{model_id}  — detailed results for one model
  GET  /runs                — list all evaluation runs with status
  GET  /runs/{run_id}       — one run with every single result
  GET  /runs/{run_id}/results — results of one run, filtered and in pages
  GET  /costs               — average cost per model and task of a dataset (cost estimates)
  GET  /health              — liveness check
"""

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import database as db
import leaderboard
import schemas
from config import (
    DEFAULT_REPETITIONS,
    DEFAULT_TASKS_PER_CATEGORY,
    GENERATION_CONFIG,
    MAX_REPETITIONS,
    MAX_TASKS_PER_CATEGORY,
)
from evaluator import UnknownDatasetError, load_datasets, load_tasks, plan_run, run_evaluation, sync_tasks
from models import build_default_models, configured_model_ids

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    sync_tasks()  # a broken dataset file (duplicate id, missing key) stops the start here
    db.sync_models(configured_model_ids())  # models no longer in config.py are hidden
    cleaned = db.fail_stale_runs()
    if cleaned:
        log.warning("%d stale run(s) from previous session marked as failed.", cleaned)
    log.info("Database initialised. API ready.")
    yield


app = FastAPI(
    title="LLM Evaluation Framework",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # the app only runs locally
    allow_methods=["*"],
    allow_headers=["*"],
)

_active_task: asyncio.Task | None = None


class RunConfig(BaseModel):
    dataset: str = Field(min_length=1)  # no default: every run needs an explicit dataset
    repetitions: int = Field(default=DEFAULT_REPETITIONS, ge=1, le=MAX_REPETITIONS)
    tasks_per_category: int = Field(default=DEFAULT_TASKS_PER_CATEGORY, ge=1, le=MAX_TASKS_PER_CATEGORY)


# ---------------------------------------------------------------------------
# Background worker
# ---------------------------------------------------------------------------

async def _run_evaluation_bg(config: RunConfig) -> None:
    global _active_task
    models = build_default_models()
    try:
        await run_evaluation(
            dataset=config.dataset,
            models=models,
            repetitions=config.repetitions,
            tasks_per_category=config.tasks_per_category,
        )
    except asyncio.CancelledError:
        log.warning("Evaluation run cancelled by user.")
        db.fail_stale_runs()
    except Exception:
        log.exception("Background evaluation failed")
    finally:
        _active_task = None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
# The reading routes are plain functions on purpose: FastAPI runs them in a thread pool,
# so their file and database access does not block the event loop of a running
# evaluation (which would also inflate the measured latencies). Routes that touch the
# evaluation task must stay async, because asyncio tasks belong to the event loop.

@app.get("/models", response_model=list[schemas.RegisteredModel])
def list_models() -> list[dict[str, Any]]:
    return db.get_all_models()


def _require_dataset(dataset: str) -> list[dict[str, Any]]:
    """The tasks of a dataset, or a 404 naming the datasets that exist."""
    try:
        return load_tasks(dataset)
    except UnknownDatasetError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _resolve_scope(scope: leaderboard.Scope, run: int | None) -> leaderboard.Scope:
    """A run id wins over the last/all scope."""
    return run if run is not None else scope


@app.get("/datasets", response_model=list[schemas.Dataset])
def list_datasets() -> list[dict[str, Any]]:
    result = []
    for name, tasks in load_datasets().items():
        categories: dict[str, int] = {}
        for task in tasks:
            categories[task["category"]] = categories.get(task["category"], 0) + 1
        result.append({"name": name, "n_tasks": len(tasks), "categories": categories})
    return result


@app.get("/tasks", response_model=list[schemas.Task], response_model_exclude_unset=True)
def list_tasks(dataset: str | None = None) -> list[dict[str, Any]]:
    """Tasks from the dataset files, with the average score over all valid results."""
    if dataset is None:
        tasks = [t for ts in load_datasets().values() for t in ts]
    else:
        tasks = _require_dataset(dataset)
    stats = db.get_task_stats()
    return [
        {**t, "n_valid": stats.get(t["id"], {}).get("n_valid", 0), "avg_score": stats.get(t["id"], {}).get("avg_score")}
        for t in sorted(tasks, key=lambda t: (t["dataset"], t["category"], t["id"]))
    ]


@app.post("/run", status_code=202, response_model=schemas.ActionResult)
async def trigger_run(config: RunConfig) -> dict[str, str]:
    global _active_task
    if _active_task is not None and not _active_task.done():
        log.warning("Run triggered but one is already in progress — rejected.")
        raise HTTPException(status_code=409, detail="An evaluation run is already in progress.")

    _require_dataset(config.dataset)
    log.info(
        "Evaluation run triggered — dataset=%s reps=%d tasks_per_cat=%d",
        config.dataset, config.repetitions, config.tasks_per_category,
    )
    _active_task = asyncio.create_task(_run_evaluation_bg(config))
    return {"status": "started", "message": "Evaluation run triggered. Poll /runs for progress."}


@app.get("/run/plan", response_model=schemas.RunPlan)
def get_run_plan(
    dataset: str = Query(min_length=1),
    repetitions: int = Query(default=DEFAULT_REPETITIONS, ge=1, le=MAX_REPETITIONS),
    tasks_per_category: int = Query(default=DEFAULT_TASKS_PER_CATEGORY, ge=1, le=MAX_TASKS_PER_CATEGORY),
) -> dict[str, Any]:
    """What a run with these settings would do: models, task count, evaluations, judge calls."""
    _require_dataset(dataset)
    return plan_run(build_default_models(), repetitions, tasks_per_category, dataset)


@app.post("/run/cancel", status_code=200, response_model=schemas.ActionResult)
async def cancel_run() -> dict[str, str]:
    global _active_task
    if _active_task is None or _active_task.done():
        raise HTTPException(status_code=409, detail="No evaluation run is currently in progress.")

    log.info("Cancellation requested by user.")
    _active_task.cancel()
    return {"status": "cancelled", "message": "Evaluation run is being cancelled."}


@app.delete("/results", status_code=200, response_model=schemas.ActionResult)
async def reset_results() -> dict[str, str]:
    global _active_task
    if _active_task is not None and not _active_task.done():
        raise HTTPException(status_code=409, detail="Cannot reset while a run is in progress.")
    log.info("Leaderboard reset by user.")
    db.reset_results()
    return {"status": "ok", "message": "All results cleared."}


# exclude_unset: n_datasets and n_datasets_total exist in the allrounder only.
@app.get("/results", response_model=list[schemas.LeaderboardRow], response_model_exclude_unset=True)
def get_leaderboard(
    dataset: str | None = None,
    scope: Literal["all", "last"] = "all",
    run: int | None = Query(default=None, ge=1),
) -> list[dict[str, Any]]:
    """
    Leaderboard of one dataset. Without a dataset: scope "last" is the latest run of any
    dataset; scope "all" is the allrounder, which averages the datasets with equal weight.
    A single run needs its dataset.
    """
    if dataset is not None:
        _require_dataset(dataset)
        return leaderboard.get_leaderboard(_resolve_scope(scope, run), dataset)
    if run is not None:
        raise HTTPException(status_code=422, detail="A single run needs a dataset (it belongs to one).")
    return leaderboard.get_last_run_leaderboard() if scope == "last" else leaderboard.get_allrounder()


@app.get("/excluded-results", response_model=schemas.ExcludedResults)
def get_excluded_results(dataset: str | None = None, scope: Literal["all", "last"] = "all") -> dict[str, int]:
    """What the leaderboard of the same dataset and scope leaves out."""
    if dataset is not None:
        _require_dataset(dataset)
    return leaderboard.get_excluded_results(scope, dataset)


@app.get("/results/{model_id:path}", response_model=schemas.ModelDetail)
def get_model_results(
    model_id: str,
    dataset: str | None = None,
    scope: Literal["all", "last"] = "all",
    run: int | None = Query(default=None, ge=1),
) -> dict[str, Any]:
    # ":path" because model ids can contain a slash (e.g. "openrouter-deepseek/deepseek-v4-flash"). A
    # percent-encoded slash (%2F) is decoded before routing, so a plain {model_id} would not match.
    if dataset is not None:
        _require_dataset(dataset)
    detail = leaderboard.get_model_detail(model_id, _resolve_scope(scope, run), dataset)
    if not detail["category_scores"] and not detail["task_results"]:
        raise HTTPException(status_code=404, detail=f"No results found for model '{model_id}'.")
    return detail


@app.get("/runs", response_model=list[schemas.Run])
def list_runs() -> list[dict[str, Any]]:
    return db.list_runs()


@app.get("/runs/{run_id}", response_model=schemas.RunDetail)
def get_run(run_id: int) -> dict[str, Any]:
    """One run with all its results: answers, scores, judge verdicts. Nothing aggregated."""
    run = db.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found.")
    return {"run": run, "results": db.get_run_results(run_id)}


@app.get("/runs/{run_id}/results", response_model=schemas.RunResultPage)
def get_run_result_page(
    run_id: int,
    model_id: str | None = None,
    task_id: str | None = None,
    status: str | None = None,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    """
    Results of one run, filtered and paged in SQL. For clients that must not load a whole
    run (the MCP server): reading a run of several MB while an evaluation runs slows it down.
    """
    if db.get_run(run_id) is None:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found.")
    return {
        "n_matching": db.count_run_results(run_id, model_id, task_id, status),
        "results": db.get_run_results(run_id, model_id, task_id, status, limit, offset),
    }


@app.get("/costs", response_model=list[schemas.CostRow])
def get_costs(dataset: str = Query(min_length=1)) -> list[dict[str, Any]]:
    """Average cost per model and task in the comparable runs of a dataset, with today's settings."""
    _require_dataset(dataset)
    return db.get_cost_history(dataset, GENERATION_CONFIG)


@app.get("/health", response_model=schemas.Health)
async def health() -> dict[str, str]:
    return {"status": "ok"}
