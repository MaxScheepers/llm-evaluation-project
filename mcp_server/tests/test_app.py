"""The HTTP transport: only requests that name this machine get through (DNS rebinding)."""

import pytest
from starlette.testclient import TestClient

import app
from config import load_settings

INITIALIZE = {
    "jsonrpc": "2.0", "id": 1, "method": "initialize",
    "params": {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}},
}
HEADERS = {"Accept": "application/json, text/event-stream"}


@pytest.fixture
def http(backend):
    with TestClient(app.create_app(load_settings({}), backend), base_url="http://127.0.0.1:8001") as client:
        yield client


def test_local_request_is_answered(http):
    response = http.post("/mcp", json=INITIALIZE, headers=HEADERS)
    assert response.status_code == 200
    assert response.json()["result"]["serverInfo"]["name"] == "llm-eval"


@pytest.mark.parametrize("host", ["evil.example:8001", "192.168.1.20:8001", "127.0.0.1:9999"])
def test_foreign_host_is_refused(http, host):
    assert http.post("/mcp", json=INITIALIZE, headers={**HEADERS, "Host": host}).status_code == 421


def test_foreign_origin_is_refused(http):
    response = http.post("/mcp", json=INITIALIZE, headers={**HEADERS, "Origin": "http://evil.example"})
    assert response.status_code == 403


def test_local_origin_is_allowed(http):
    response = http.post("/mcp", json=INITIALIZE, headers={**HEADERS, "Origin": "http://localhost:8001"})
    assert response.status_code == 200
