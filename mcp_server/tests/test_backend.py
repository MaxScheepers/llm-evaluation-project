import httpx
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from backend import Backend

pytestmark = pytest.mark.anyio


def backend_answering(response: httpx.Response) -> Backend:
    return Backend("http://backend:8000", transport=httpx.MockTransport(lambda request: response))


async def test_unset_parameters_are_not_sent(backend, fake):
    await backend.get("/runs", {"dataset": None, "scope": "all"})
    assert str(fake.requests[0].url) == "http://backend:8000/runs?scope=all"


async def test_error_detail_reaches_the_model():
    with pytest.raises(ToolError, match="409: An evaluation run is already in progress."):
        await backend_answering(httpx.Response(409, json={"detail": "An evaluation run is already in progress."})).post("/run")


async def test_validation_errors_are_listed():
    detail = [{"loc": ["query", "dataset"], "msg": "Field required"}]
    with pytest.raises(ToolError, match="query.dataset: Field required"):
        await backend_answering(httpx.Response(422, json={"detail": detail})).get("/run/plan")


async def test_unreachable_backend_says_how_to_start_it():
    def refuse(request):
        raise httpx.ConnectError("connection refused")

    with pytest.raises(ToolError, match="just up"):
        await Backend("http://backend:8000", transport=httpx.MockTransport(refuse)).get("/models")
