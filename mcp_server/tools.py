"""
The tools the model sees. Name, docstring and parameter descriptions are the prompt the model
reads to decide which tool to call, so they say when to use a tool, not only what it does.

Reading tools carry read_only_hint, so a client may allow them without asking each time.
"""

from typing import Annotated, Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations
from pydantic import Field

import shaping
from backend import Backend

READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)

Dataset = Annotated[str, Field(description="Dataset name, as list_datasets returns it, e.g. 'bank_support'.")]
OptionalDataset = Annotated[
    str | None, Field(description="Dataset name. Leave empty for all datasets.")
]
Scope = Annotated[
    Literal["all", "last"],
    Field(description="'all': every comparable run; 'last': only the most recent run."),
]
RunId = Annotated[int | None, Field(ge=1, description="Restrict to one run (needs its dataset).")]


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
        detail = await backend.get(f"/results/{model_id}", {"dataset": dataset, "scope": scope, "run": run_id})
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
        limit: Annotated[int, Field(ge=1, le=100, description="Results per page.")] = 20,
        offset: Annotated[int, Field(ge=0, description="First result of the page; use next_offset.")] = 0,
        details: Annotated[
            bool, Field(description="Include prompt, reference answer and the judge's checks; answers uncut.")
        ] = False,
    ) -> dict[str, Any]:
        """
        One run: its settings, a summary per model, and one page of single results (answer,
        score, latency, tokens, cost). Filter by model and task to look at specific answers.
        """
        detail = await backend.get(f"/runs/{run_id}")
        return shaping.run_page(
            detail, model_id=model_id, task_id=task_id, status=status, limit=limit, offset=offset, details=details
        )
