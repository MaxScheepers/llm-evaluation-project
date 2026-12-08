"""
The tools the model sees. Name, docstring and parameter descriptions are the prompt the model
reads to decide which tool to call, so they say when to use a tool, not only what it does.

Reading tools carry read_only_hint, so a client may allow them without asking each time.
"""

from typing import Annotated, Any, Literal
from urllib.parse import quote

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations
from pydantic import Field

import costs
import shaping
from backend import Backend

READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)
# Starts a run that calls paid cloud models. Not read-only, so a client asks before each call.
STARTS_RUN = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=True)
# Stops the running evaluation; its unfinished part is lost and the run is marked failed.
STOPS_RUN = ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=True, open_world_hint=False)

Dataset = Annotated[str, Field(description="Dataset name, as list_datasets returns it, e.g. 'bank_support'.")]
OptionalDataset = Annotated[
    str | None, Field(description="Dataset name. Leave empty for all datasets.")
]
Scope = Annotated[
    Literal["all", "last"],
    Field(description="'all': every comparable run; 'last': only the most recent run."),
]
RunId = Annotated[int | None, Field(ge=1, description="Restrict to one run (needs its dataset).")]
# Same limits as the backend (backend/config.py); the backend checks them again.
MAX_DETAIL_PAGE = 10
Repetitions = Annotated[int, Field(ge=1, le=5, description="How often every task is asked (1-5).")]
TasksPerCategory = Annotated[int, Field(ge=1, le=10, description="Tasks per category (1-10).")]


def register(server: MCPServer, backend: Backend) -> None:
    """Add all tools to the server."""

    @server.tool(annotations=READ_ONLY)
    async def list_models() -> list[dict[str, Any]]:
        """List the models the platform evaluates: id, provider (ollama = local, openrouter = cloud) and type."""
        return await backend.get("/models")

    @server.tool(annotations=READ_ONLY)
    async def list_datasets() -> list[dict[str, Any]]:
        """List the task datasets with their number of tasks per category. Start here to learn the dataset names."""
        return await backend.get("/datasets")

    @server.tool(annotations=READ_ONLY)
    async def list_tasks(dataset: OptionalDataset = None) -> list[dict[str, Any]]:
        """
        List the tasks: id, category, scoring method, a short prompt preview, and the average
        score over all valid results. Use get_task for the full prompt and the scoring criteria.
        """
        tasks = await backend.get("/tasks", {"dataset": dataset})
        return [shaping.compact_task(t) for t in tasks]

    @server.tool(annotations=READ_ONLY)
    async def get_task(task_id: Annotated[str, Field(description="Task id from list_tasks.")]) -> dict[str, Any]:
        """One task in full: prompt, reference answer, must / must_not criteria and its average score."""
        for task in await backend.get("/tasks"):
            if task["id"] == task_id:
                return task
        raise ToolError(f"No task with id {task_id!r}. Use list_tasks to see the ids.")

    @server.tool(annotations=READ_ONLY)
    async def get_leaderboard(
        dataset: OptionalDataset = None, scope: Scope = "all", run_id: RunId = None
    ) -> list[dict[str, Any]]:
        """
        The model ranking. With a dataset: the ranking on that dataset. Without one: scope 'all'
        is the allrounder (datasets weighted equally), scope 'last' the most recent run.
        Rows carry quality_score (0-5) with a confidence interval, rank, format rate,
        cost per 1000 answers in USD, median latency and consistency.
        Show `rank` exactly as given, never renumber it: models with the same rank cannot be
        told apart statistically. Unranked rows (ranked = false) have rank null.
        """
        return await backend.get("/results", {"dataset": dataset, "scope": scope, "run": run_id})

    @server.tool(annotations=READ_ONLY)
    async def get_excluded_results(dataset: OptionalDataset = None, scope: Scope = "all") -> dict[str, Any]:
        """How many results the leaderboard of the same dataset and scope leaves out, and why."""
        return await backend.get("/excluded-results", {"dataset": dataset, "scope": scope})

    @server.tool(annotations=READ_ONLY)
    async def get_model_results(
        model_id: Annotated[str, Field(description="Model id from list_models.")],
        dataset: OptionalDataset = None,
        scope: Scope = "all",
        run_id: RunId = None,
    ) -> dict[str, Any]:
        """
        How one model did: average score per category and one line per task (results,
        average score, failures, cost). For the single answers, use get_run with model_id.
        """
        if model_id in (".", ".."):
            raise ToolError(f"No model with id {model_id!r}. Use list_models to see the ids.")
        # Encoded as one path segment: an id like "../runs" must not reach another endpoint.
        # The backend decodes %2F before routing, so ids with a slash still match.
        path = f"/results/{quote(model_id, safe='')}"
        detail = await backend.get(path, {"dataset": dataset, "scope": scope, "run": run_id})
        return shaping.model_detail(detail)

    @server.tool(annotations=READ_ONLY)
    async def list_runs() -> list[dict[str, Any]]:
        """All evaluation runs, newest first: id, dataset, status (running/completed/failed), times and settings."""
        return await backend.get("/runs")

    @server.tool(annotations=READ_ONLY)
    async def get_run(
        run_id: Annotated[int, Field(ge=1, description="Run id from list_runs.")],
        model_id: Annotated[str | None, Field(description="Only results of this model.")] = None,
        task_id: Annotated[str | None, Field(description="Only results of this task.")] = None,
        status: Annotated[str | None, Field(description="Only results with this status, e.g. 'ok'.")] = None,
        limit: Annotated[
            int, Field(ge=1, le=100, description=f"Results per page; at most {MAX_DETAIL_PAGE} with details.")
        ] = 20,
        offset: Annotated[int, Field(ge=0, description="First result of the page; use next_offset.")] = 0,
        details: Annotated[
            bool,
            Field(description="Include prompt, reference answer and the judge's output; answers uncut. "
                              "About 10 KB per result: filter by model_id and task_id first."),
        ] = False,
    ) -> dict[str, Any]:
        """
        One run: its settings, a summary per model, and one page of single results (answer,
        score, latency, tokens, cost). Filter by model and task to look at specific answers.
        """
        if details and limit > MAX_DETAIL_PAGE:
            raise ToolError(
                f"With details=true, limit can be at most {MAX_DETAIL_PAGE}: each result is about 10 KB. "
                "Narrow the results down with model_id and task_id."
            )
        # Small requests only: loading a whole run (several MB) slows down a running evaluation.
        run = next((r for r in await backend.get("/runs") if r["id"] == run_id), None)
        if run is None:
            raise ToolError(f"No run with id {run_id}. Use list_runs to see the ids.")
        leaderboard = await backend.get("/results", {"dataset": run["dataset"], "run": run_id})
        params = {"model_id": model_id, "task_id": task_id, "status": status, "limit": limit, "offset": offset}
        page = await backend.get(f"/runs/{run_id}/results", params)
        return shaping.run_page(run, leaderboard, page, limit=limit, offset=offset, details=details)

    @server.tool(annotations=READ_ONLY)
    async def plan_run(
        dataset: Dataset, repetitions: Repetitions = 1, tasks_per_category: TasksPerCategory = 3
    ) -> dict[str, Any]:
        """
        What a run with these settings would do, without starting it: models, tasks,
        evaluations, judge calls, and the estimated cost in USD from earlier runs.
        Always call this before start_run and show the result to the user.
        """
        params = {"dataset": dataset, "repetitions": repetitions, "tasks_per_category": tasks_per_category}
        plan = await backend.get("/run/plan", params)
        # Averages per model and task, computed in the backend from comparable runs only.
        history = await backend.get("/costs", {"dataset": dataset})
        return {**plan, "cost_estimate": costs.estimate(plan, history)}

    @server.tool(annotations=STARTS_RUN)
    async def start_run(
        dataset: Dataset, repetitions: Repetitions = 1, tasks_per_category: TasksPerCategory = 3
    ) -> dict[str, Any]:
        """
        Start an evaluation run in the background. It calls paid cloud models: call plan_run
        with the same settings first, show the plan and cost to the user, and start only
        after the user agreed. Only one run can be active. Follow the progress with list_runs.
        """
        body = {"dataset": dataset, "repetitions": repetitions, "tasks_per_category": tasks_per_category}
        answer = await backend.post("/run", body)
        return {**answer, "next_step": "Call list_runs to follow the run; it shows status 'running' until it ends."}

    @server.tool(annotations=STOPS_RUN)
    async def cancel_run() -> dict[str, Any]:
        """Cancel the evaluation run in progress. The run is marked failed. Only when the user asks for it."""
        return await backend.post("/run/cancel")
