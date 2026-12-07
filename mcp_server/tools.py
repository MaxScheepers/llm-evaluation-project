"""
The tools the model sees. Name, docstring and parameter descriptions are the prompt the model
reads to decide which tool to call, so they say when to use a tool, not only what it does.
"""

from mcp.server.mcpserver import MCPServer

from backend import Backend


def register(server: MCPServer, backend: Backend) -> None:
    """Add all tools to the server."""
