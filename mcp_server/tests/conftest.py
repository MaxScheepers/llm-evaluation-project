"""A fake backend: answers like the REST API, from fixed data, without a network."""

import json
from typing import Any

import httpx
import pytest

from backend import Backend

RUN_PLAN = {
    "dataset": "support",
    "models": [
        {"model_id": "ollama-small", "provider": "ollama", "type": "local"},
        {"model_id": "openrouter-big", "provider": "openrouter", "type": "cloud"},
    ],
    "categories": ["faq"],
    "tasks": 2,
    "task_ids": ["t1", "t2"],
    "repetitions": 1,
    "evaluations": 4,
    "judge_calls": 4,
    "max_extraction_calls": 0,
}


def result(model_id: str, task_id: str, cost: float | None, judge: float | None = 0.01, **extra: Any) -> dict[str, Any]:
    return {
        "id": 1, "model_id": model_id, "model_name": model_id, "model_type": "cloud", "task_id": task_id,
        "category": "faq", "prompt": "p" * 300, "reference_answer": "ref", "run_index": 0,
        "model_answer": "a" * 600, "quality_score": 4.0, "status": "ok", "failure_type": None,
        "cost_usd": cost, "judge_cost_usd": judge, "judge_raw": "{}", "judge_checks": [],
        "judge_reasoning": None, "unit_tests": None, "task_changed": False, **extra,
    }


def cost(model_id: str, task_id: str, avg: float | None, judge: float = 0.01, n: int = 1) -> dict[str, Any]:
    """A row of GET /costs."""
    return {"model_id": model_id, "task_id": task_id, "n": n, "n_cost": 0 if avg is None else n,
            "avg_cost_usd": avg, "avg_judge_cost_usd": judge}


COSTS = [
    cost("ollama-small", "t1", None), cost("ollama-small", "t2", None),
    cost("openrouter-big", "t1", 0.002), cost("openrouter-big", "t2", 0.004),
]

RUN_1 = {
    "run": {"id": 1, "dataset": "support", "status": "completed"},
    "results": [
        result("ollama-small", "t1", None),
        result("ollama-small", "t2", None),
        result("openrouter-big", "t1", 0.002),
        result("openrouter-big", "t2", 0.004),
    ],
}


class FakeBackend:
    """Routes requests to fixed answers and records what was sent."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.run_active = False

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path, method = request.url.path, request.method
        if method == "GET" and path == "/runs":
            return httpx.Response(200, json=[{"id": 1, "dataset": "support", "status": "completed"},
                                             {"id": 2, "dataset": "other", "status": "completed"}])
        if method == "GET" and path == "/runs/1/results":
            params = request.url.params
            rows = [r for r in RUN_1["results"]
                    if all(params.get(k) in (None, r[k]) for k in ("model_id", "task_id", "status"))]
            offset, limit = int(params.get("offset", 0)), int(params.get("limit", 20))
            return httpx.Response(200, json={"n_matching": len(rows), "results": rows[offset:offset + limit]})
        if method == "GET" and path.startswith("/runs/"):
            return httpx.Response(404, json={"detail": f"Run {path.split('/')[2]} not found."})
        if method == "GET" and path == "/results":
            return httpx.Response(200, json=[{"model_id": "openrouter-big", "rank": 1, "quality_score": 4.0,
                                              "n_valid": 2, "n_total": 2, "extra": "dropped"}])
        if method == "GET" and path == "/costs":
            return httpx.Response(200, json=COSTS)
        if method == "GET" and path == "/run/plan":
            return httpx.Response(200, json=RUN_PLAN)
        if method == "GET" and path == "/tasks":
            return httpx.Response(200, json=[{"id": "t1", "dataset": "support", "category": "faq",
                                              "scoring_method": "llm_judge", "prompt": "x" * 500,
                                              "reference_answer": "r", "n_valid": 2, "avg_score": 4.0}])
        if method == "POST" and path == "/run":
            if self.run_active:
                return httpx.Response(409, json={"detail": "An evaluation run is already in progress."})
            self.run_active = True
            return httpx.Response(202, json={"status": "started", "message": "Evaluation run triggered."})
        if method == "POST" and path == "/run/cancel":
            return httpx.Response(409, json={"detail": "No evaluation run is currently in progress."})
        return httpx.Response(404, json={"detail": "Not Found"})

    def body_of(self, index: int) -> Any:
        return json.loads(self.requests[index].content)


@pytest.fixture
def fake() -> FakeBackend:
    return FakeBackend()


@pytest.fixture
def backend(fake: FakeBackend) -> Backend:
    return Backend("http://backend:8000", transport=httpx.MockTransport(fake.handle))


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"
