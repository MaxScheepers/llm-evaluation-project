"""The tools as a client sees them: a real MCP client talks to the server in-process."""

import pytest
from mcp import Client

import app
from config import load_settings

pytestmark = pytest.mark.anyio

READING = {"list_models", "list_datasets", "list_tasks", "get_task", "get_leaderboard", "get_excluded_results",
           "get_model_results", "list_runs", "get_run", "plan_run"}
WRITING = {"start_run", "cancel_run"}


@pytest.fixture
async def client(backend):
    async with Client(app.create_server(load_settings({}), backend)) as client:
        yield client


async def test_tool_list_and_annotations(client):
    tools = {tool.name: tool for tool in (await client.list_tools()).tools}
    assert set(tools) == READING | WRITING
    assert all(tools[name].annotations.read_only_hint for name in READING)
    assert not any(tools[name].annotations.read_only_hint for name in WRITING)
    assert tools["start_run"].annotations.open_world_hint
    assert "plan_run" in tools["start_run"].description
    # Every parameter is described: the description is what the model reads.
    for tool in tools.values():
        for name, schema in tool.input_schema.get("properties", {}).items():
            assert schema.get("description"), f"{tool.name}.{name} has no description"


async def test_schema_limits_reject_bad_arguments_before_the_backend(client, fake):
    result = await client.call_tool("start_run", {"dataset": "support", "repetitions": 9})
    assert result.is_error
    assert fake.requests == []


async def test_plan_run_adds_the_cost_estimate_from_the_cost_history(client, fake):
    result = await client.call_tool("plan_run", {"dataset": "support"})
    plan = result.structured_content
    assert plan["evaluations"] == 4
    assert plan["cost_estimate"]["total_usd"] == pytest.approx(0.006 + 0.04)
    # Two small requests; no run is loaded as a whole.
    assert [(r.url.path, r.url.params.get("dataset")) for r in fake.requests] == [
        ("/run/plan", "support"), ("/costs", "support")]


async def test_start_run_posts_the_settings(client, fake):
    result = await client.call_tool("start_run", {"dataset": "support", "repetitions": 2})
    assert not result.is_error
    assert fake.body_of(0) == {"dataset": "support", "repetitions": 2, "tasks_per_category": 3}
    assert "list_runs" in result.structured_content["next_step"]


async def test_backend_refusal_reaches_the_model_as_tool_error(client):
    await client.call_tool("start_run", {"dataset": "support"})
    second = await client.call_tool("start_run", {"dataset": "support"})
    assert second.is_error
    assert "already in progress" in second.content[0].text


async def test_get_task_and_unknown_task(client):
    task = await client.call_tool("get_task", {"task_id": "t1"})
    assert task.structured_content["reference_answer"] == "r"
    missing = await client.call_tool("get_task", {"task_id": "nope"})
    assert missing.is_error and "list_tasks" in missing.content[0].text


async def test_get_run_is_paged_by_the_backend(client, fake):
    result = await client.call_tool("get_run", {"run_id": 1, "model_id": "openrouter-big", "limit": 1})
    page = result.structured_content
    assert page["n_matching"] == 2 and len(page["results"]) == 1 and page["next_offset"] == 1
    assert page["run"]["dataset"] == "support"
    assert page["models"] == [{"model_id": "openrouter-big", "rank": 1, "quality_score": 4.0, "n_valid": 2,
                               "n_total": 2, "n_judge_error": None, "format_rate": None, "latency_ms": None,
                               "cost_per_1000_usd": None}]
    assert "/runs/1" not in [r.url.path for r in fake.requests]  # never the whole run
    assert fake.requests[-1].url.params["model_id"] == "openrouter-big"


async def test_get_run_with_details_allows_small_pages_only(client, fake):
    result = await client.call_tool("get_run", {"run_id": 1, "details": True, "limit": 50})
    assert result.is_error and "at most 10" in result.content[0].text
    assert fake.requests == []
    ok = await client.call_tool("get_run", {"run_id": 1, "details": True, "limit": 10})
    assert not ok.is_error


async def test_get_run_of_an_unknown_run(client):
    result = await client.call_tool("get_run", {"run_id": 7})
    assert result.is_error and "list_runs" in result.content[0].text


@pytest.mark.parametrize("model_id", ["../runs", "../../run/plan?dataset=x", "a#b"])
async def test_model_id_cannot_reach_other_endpoints(client, fake, model_id):
    await client.call_tool("get_model_results", {"model_id": model_id})
    request = fake.requests[-1]
    assert request.url.raw_path.startswith(b"/results/") and b"/" not in request.url.raw_path[len(b"/results/"):]
    assert request.url.params.get("dataset") is None


async def test_model_id_with_slash_is_sent_encoded(client, fake):
    await client.call_tool("get_model_results", {"model_id": "openrouter-deepseek/deepseek-v4-pro"})
    assert fake.requests[-1].url.raw_path.startswith(b"/results/openrouter-deepseek%2Fdeepseek-v4-pro")


async def test_dot_ids_are_refused(client, fake):
    result = await client.call_tool("get_model_results", {"model_id": ".."})
    assert result.is_error and fake.requests == []
