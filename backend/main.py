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

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

import database as db
from evaluator import run_evaluation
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


# ---------------------------------------------------------------------------
# Background worker
# ---------------------------------------------------------------------------

async def _run_evaluation_bg() -> None:
    global _active_run_id
    models = build_default_models()
    _active_run_id = -1
    try:
        run_id = await run_evaluation(models=models)
        _active_run_id = run_id
    except Exception as exc:
        log.error("Background evaluation failed: %s", exc)
        _active_run_id = None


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
async def trigger_run(background_tasks: BackgroundTasks) -> dict[str, str]:
    global _active_run_id
    if _active_run_id == -1:
        log.warning("Run triggered but one is already in progress — rejected.")
        raise HTTPException(status_code=409, detail="An evaluation run is already in progress.")

    log.info("Evaluation run triggered by user.")
    background_tasks.add_task(_run_evaluation_bg)
    _active_run_id = -1
    return {"status": "started", "message": "Evaluation run triggered. Poll /runs for progress."}


@app.get("/results", response_model=list[dict[str, Any]])
async def get_leaderboard() -> list[dict[str, Any]]:
    return db.get_leaderboard()


@app.get("/results/{model_id}", response_model=dict[str, Any])
async def get_model_results(model_id: str) -> dict[str, Any]:
    detail = db.get_model_detail(model_id)
    if not detail["category_scores"] and not detail["task_results"]:
        raise HTTPException(status_code=404, detail=f"No results found for model '{model_id}'.")
    return detail


@app.get("/runs", response_model=list[dict[str, Any]])
async def list_runs() -> list[dict[str, Any]]:
    with db.get_connection() as conn:
        rows = conn.execute(
            "SELECT id, status, started_at, finished_at FROM runs ORDER BY id DESC"
        ).fetchall()
    return [dict(r) for r in rows]


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
