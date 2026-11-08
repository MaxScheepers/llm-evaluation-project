"""
FastAPI application for the LLM Evaluation Framework.

Endpoints:
  GET  /models              — list registered models
  GET  /tasks               — list all tasks
  POST /run                 — trigger a full evaluation run (async background task)
  POST /run/cancel          — cancel the currently running evaluation
  GET  /results             — aggregated leaderboard
  GET  /results/{model_id}  — detailed results for one model
  GET  /runs                — list all evaluation runs with status
"""

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import database as db
from evaluator import plan_run, run_evaluation
from models import build_default_models

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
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
    allow_origins=["http://localhost:3000", "https://*.vercel.app"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_active_run_id: int | None = None
_active_task: asyncio.Task | None = None


class RunConfig(BaseModel):
    repetitions: int = Field(default=1, ge=1, le=5)
    tasks_per_category: int = Field(default=3, ge=1, le=10)


# ---------------------------------------------------------------------------
# Background worker
# ---------------------------------------------------------------------------

async def _run_evaluation_bg(config: RunConfig) -> None:
    global _active_run_id, _active_task
    models = build_default_models()
    try:
        run_id = await run_evaluation(
            models=models,
            repetitions=config.repetitions,
            tasks_per_category=config.tasks_per_category,
        )
        _active_run_id = run_id
    except asyncio.CancelledError:
        log.warning("Evaluation run cancelled by user.")
        db.fail_stale_runs()
        _active_run_id = None
    except Exception as exc:
        log.error("Background evaluation failed: %s", exc)
        _active_run_id = None
    finally:
        _active_task = None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/models", response_model=list[dict[str, Any]])
async def list_models() -> list[dict[str, Any]]:
    return db.get_all_models()


@app.get("/tasks", response_model=list[dict[str, Any]])
async def list_tasks() -> list[dict[str, Any]]:
    return db.get_all_tasks()


@app.post("/run", status_code=202)
async def trigger_run(config: RunConfig = RunConfig()) -> dict[str, str]:
    global _active_run_id, _active_task
    if _active_task is not None and not _active_task.done():
        log.warning("Run triggered but one is already in progress — rejected.")
        raise HTTPException(status_code=409, detail="An evaluation run is already in progress.")

    log.info("Evaluation run triggered — reps=%d tasks_per_cat=%d", config.repetitions, config.tasks_per_category)
    _active_run_id = -1
    _active_task = asyncio.create_task(_run_evaluation_bg(config))
    return {"status": "started", "message": "Evaluation run triggered. Poll /runs for progress."}


@app.get("/run/plan", response_model=dict[str, Any])
async def get_run_plan(
    repetitions: int = Query(default=1, ge=1, le=5),
    tasks_per_category: int = Query(default=3, ge=1, le=10),
) -> dict[str, Any]:
    """What a run with these settings would do: models, task count, evaluations, judge calls."""
    return plan_run(build_default_models(), repetitions, tasks_per_category)


@app.post("/run/cancel", status_code=200)
async def cancel_run() -> dict[str, str]:
    global _active_task
    if _active_task is None or _active_task.done():
        raise HTTPException(status_code=409, detail="No evaluation run is currently in progress.")

    log.info("Cancellation requested by user.")
    _active_task.cancel()
    return {"status": "cancelled", "message": "Evaluation run is being cancelled."}


@app.delete("/results", status_code=200)
async def reset_results() -> dict[str, str]:
    global _active_task
    if _active_task is not None and not _active_task.done():
        raise HTTPException(status_code=409, detail="Cannot reset while a run is in progress.")
    log.info("Leaderboard reset by user.")
    db.reset_results()
    return {"status": "ok", "message": "All results cleared."}


@app.get("/results", response_model=list[dict[str, Any]])
async def get_leaderboard(scope: db.Scope = "all") -> list[dict[str, Any]]:
    return db.get_leaderboard(scope)


# ":path" because model ids can contain a slash (e.g. "groq-qwen/qwen3.8-27b"). A
# percent-encoded slash (%2F) is decoded before routing, so a plain {model_id} would not match.
@app.get("/results/{model_id:path}", response_model=dict[str, Any])
async def get_model_results(model_id: str, scope: db.Scope = "all") -> dict[str, Any]:
    detail = db.get_model_detail(model_id, scope)
    if not detail["category_scores"] and not detail["task_results"]:
        raise HTTPException(status_code=404, detail=f"No results found for model '{model_id}'.")
    return detail


@app.get("/runs", response_model=list[dict[str, Any]])
async def list_runs() -> list[dict[str, Any]]:
    with db.get_connection() as conn:
        rows = conn.execute(
            "SELECT id, status, started_at, finished_at, repetitions, tasks_per_category, judge_model "
            "FROM runs ORDER BY id DESC"
        ).fetchall()
    return [dict(r) for r in rows]


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
