"""
Client for the REST backend. The only module of the MCP server that talks to the network.

Every failure becomes a ToolError with a message the model can act on: the backend's own
`detail` for 4xx answers (e.g. "An evaluation run is already in progress."), a hint to
start the stack when the backend does not answer.
"""

from typing import Any

import httpx
from mcp.server.mcpserver.exceptions import ToolError

TIMEOUT_SECONDS = 30.0


class Backend:
    def __init__(self, base_url: str, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.base_url = base_url
        # transport: tests pass an httpx.MockTransport instead of a real connection.
        self._transport = transport

    async def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        return await self._request("GET", path, params=params)

    async def post(self, path: str, json: dict[str, Any] | None = None) -> Any:
        return await self._request("POST", path, json=json)

    async def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        if kwargs.get("params"):
            # Leave out unset filters instead of sending "None".
            kwargs["params"] = {k: v for k, v in kwargs["params"].items() if v is not None}
        # One client per call: the calls are rare, and nothing has to be closed on shutdown.
        async with httpx.AsyncClient(
            base_url=self.base_url, timeout=TIMEOUT_SECONDS, transport=self._transport
        ) as client:
            try:
                response = await client.request(method, path, **kwargs)
            except httpx.TimeoutException as exc:
                raise ToolError(
                    f"The backend at {self.base_url} did not answer within {TIMEOUT_SECONDS:.0f} s."
                ) from exc
            except httpx.TransportError as exc:
                raise ToolError(
                    f"The backend at {self.base_url} is not reachable. Start the stack with `just up`."
                ) from exc
        if response.is_error:
            raise ToolError(f"Backend answered {response.status_code}: {_detail(response)}")
        try:
            return response.json()
        except ValueError as exc:
            raise ToolError(f"Backend answered {response.status_code} without JSON: {_snippet(response)}") from exc


def _snippet(response: httpx.Response) -> str:
    return response.text[:300] or response.reason_phrase


def _detail(response: httpx.Response) -> str:
    """FastAPI puts the reason into `detail`: a string, or a list of validation errors."""
    try:
        body = response.json()
    except ValueError:
        return _snippet(response)  # e.g. an HTML error page of a proxy
    detail = body.get("detail") if isinstance(body, dict) else None
    if detail is None:
        return _snippet(response)
    if isinstance(detail, list):
        return "; ".join(
            f"{'.'.join(map(str, e.get('loc', [])))}: {e.get('msg')}" if isinstance(e, dict) else str(e)
            for e in detail
        )
    return str(detail)
