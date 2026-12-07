"""
Entry point of the MCP server: Streamable HTTP transport in front of the REST backend.

    Claude Code ──HTTP /mcp──► this server ──REST──► backend

Run it with `python app.py`; docker-compose.yml starts it as the service `mcp-server`.
"""

import logging
import sys

import uvicorn
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette

import tools
from backend import Backend
from config import ConfigError, Settings, load_settings

log = logging.getLogger("mcp-server")

INSTRUCTIONS = """\
Read access to a local LLM evaluation platform, plus starting and cancelling evaluation runs.
The platform runs tasks of a dataset against several models, scores every answer (0-5) and
ranks the models. Start with list_datasets and get_leaderboard for an overview; drill down
with get_model_results, list_runs and get_run. Before start_run, always call plan_run and
show the user the plan and the estimated cost: a run calls paid cloud models."""


def create_server(settings: Settings, backend: Backend | None = None) -> MCPServer:
    server = MCPServer(name="llm-eval", instructions=INSTRUCTIONS, version="0.1.0")
    tools.register(server, backend or Backend(settings.backend_url))
    return server


def create_app(settings: Settings, backend: Backend | None = None) -> Starlette:
    """
    The HTTP app. Stateless: every request stands alone and the server keeps no session,
    so the server never pushes messages to the client. Nothing here needs that.
    """
    security = TransportSecuritySettings(
        # Set explicitly: the SDK enables the check by itself only when it binds to a
        # loopback address, and inside Docker it binds to 0.0.0.0.
        enable_dns_rebinding_protection=True,
        allowed_hosts=settings.allowed_hosts,
        allowed_origins=settings.allowed_origins,
    )
    return create_server(settings, backend).streamable_http_app(
        stateless_http=True,
        json_response=True,
        transport_security=security,
        host=settings.bind_host,
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s — %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per backend call is noise
    try:
        settings = load_settings()
    except ConfigError as exc:
        log.error("%s", exc)
        sys.exit(1)
    log.info("MCP server on %s:%d/mcp, backend %s", settings.bind_host, settings.port, settings.backend_url)
    uvicorn.run(create_app(settings), host=settings.bind_host, port=settings.port)


if __name__ == "__main__":
    main()
