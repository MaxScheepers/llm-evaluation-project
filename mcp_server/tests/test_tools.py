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


async def test_plan_run_adds_the_cost_estimate_from_runs_of_the_dataset(client, fake):
    result = await client.call_tool("plan_run", {"dataset": "support"})
    plan = result.structured_content
    assert plan["evaluations"] == 4
    assert plan["cost_estimate"]["total_usd"] == pytest.approx(0.006 + 0.04)
    fetched = [r.url.path for r in fake.requests]
    assert "/runs/1" in fetched and "/runs/2" not in fetched  # run 2 is another dataset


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


async def test_get_run_is_paged(client):
    result = await client.call_tool("get_run", {"run_id": 1, "limit": 3})
    page = result.structured_content
    assert len(page["results"]) == 3 and page["next_offset"] == 3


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
