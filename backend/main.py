"""
FastAPI application for the LLM Evaluation Framework.

Endpoints:
  GET  /models              — list registered models
  GET  /tasks               — list all tasks
  POST /run                 — trigger a full evaluation run (async background task)
  GET  /results             — aggregated leaderboard
  GET  /results/{model_id}  — detailed results for one model
  GET  /runs                — list all evaluation runs with status
"""

from contextlib import asynccontextmanager
from typing import Any

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

import database as db
from evaluator import run_evaluation
from models import build_default_models


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise the database on startup."""
    db.init_db()
    yield


app = FastAPI(
    title="LLM Evaluation Framework",
    version="0.1.0",
    lifespan=lifespan,
)

# Allow the Next.js dev server and Vercel production frontend to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "https://*.vercel.app"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Tracks the currently running evaluation (run_id or None)
_active_run_id: int | None = None


# ---------------------------------------------------------------------------
# Background worker
# ---------------------------------------------------------------------------

async def _run_evaluation_bg() -> None:
    global _active_run_id
    models = build_default_models()
    _active_run_id = -1  # sentinel: running
    try:
        run_id = await run_evaluation(models=models)
        _active_run_id = run_id
    except Exception as exc:
        print(f"[api] Background evaluation failed: {exc}")
        _active_run_id = None


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/models", response_model=list[dict[str, Any]])
async def list_models() -> list[dict[str, Any]]:
    """Return all models registered in the database."""
    return db.get_all_models()


@app.get("/tasks", response_model=list[dict[str, Any]])
async def list_tasks() -> list[dict[str, Any]]:
    """Return all evaluation tasks."""
    return db.get_all_tasks()


@app.post("/run", status_code=202)
async def trigger_run(background_tasks: BackgroundTasks) -> dict[str, str]:
    """
    Trigger a full evaluation run in the background.
    Returns 409 if a run is already in progress.
    """
    global _active_run_id
    if _active_run_id == -1:
        raise HTTPException(status_code=409, detail="An evaluation run is already in progress.")

    background_tasks.add_task(_run_evaluation_bg)
    _active_run_id = -1  # mark as started immediately
    return {"status": "started", "message": "Evaluation run triggered. Poll /runs for progress."}


@app.get("/results", response_model=list[dict[str, Any]])
async def get_leaderboard() -> list[dict[str, Any]]:
    """Return aggregated leaderboard data sorted by overall_score descending."""
    return db.get_leaderboard()


@app.get("/results/{model_id}", response_model=dict[str, Any])
async def get_model_results(model_id: str) -> dict[str, Any]:
    """Return per-category scores and all task results for a specific model."""
    detail = db.get_model_detail(model_id)
    if not detail["category_scores"] and not detail["task_results"]:
        raise HTTPException(status_code=404, detail=f"No results found for model '{model_id}'.")
    return detail


@app.get("/runs", response_model=list[dict[str, Any]])
async def list_runs() -> list[dict[str, Any]]:
    """Return all evaluation run records (id, status, started_at, finished_at)."""
    with db.get_connection() as conn:
        rows = conn.execute(
            "SELECT id, status, started_at, finished_at FROM runs ORDER BY id DESC"
        ).fetchall()
    return [dict(r) for r in rows]


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
