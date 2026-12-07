"""
Settings of the MCP server, read from environment variables.

The server must only ever be reachable from this machine. Three settings guard that:
  BACKEND_URL     where the REST backend runs; only local hosts are accepted
  MCP_BIND_HOST   address uvicorn listens on (Docker needs 0.0.0.0 inside the container;
                  docker-compose.yml publishes the port on 127.0.0.1 only)
  MCP_PORT        port in the URL clients use; the Host and Origin checks expect it
"""

import os
from dataclasses import dataclass
from urllib.parse import urlsplit

# Hosts the backend may run on: this machine, or the backend service in the compose network.
LOCAL_BACKEND_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "backend"})

DEFAULT_BACKEND_URL = "http://127.0.0.1:8000"
DEFAULT_PORT = 8001


class ConfigError(ValueError):
    """A setting that would make the server reachable from outside, or is malformed."""


@dataclass(frozen=True)
class Settings:
    backend_url: str
    bind_host: str
    port: int

    @property
    def allowed_hosts(self) -> list[str]:
        """Host header values a request may carry. Anything else is a DNS rebinding attempt."""
        return [f"127.0.0.1:{self.port}", f"localhost:{self.port}", f"[::1]:{self.port}"]

    @property
    def allowed_origins(self) -> list[str]:
        """Origin header values a request may carry. Requests without an Origin are allowed."""
        return [f"http://{host}" for host in self.allowed_hosts]


def check_backend_url(url: str) -> str:
    """The URL without a trailing slash, or ConfigError if it does not point to a local host."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ConfigError(f"BACKEND_URL must be an http(s) URL, got {url!r}.")
    if parts.hostname not in LOCAL_BACKEND_HOSTS:
        allowed = ", ".join(sorted(LOCAL_BACKEND_HOSTS))
        raise ConfigError(f"BACKEND_URL must point to a local host ({allowed}), got {parts.hostname!r}.")
    return url.rstrip("/")


def load_settings(env: dict[str, str] | None = None) -> Settings:
    env = dict(os.environ) if env is None else env
    try:
        port = int(env.get("MCP_PORT", DEFAULT_PORT))
    except ValueError as exc:
        raise ConfigError(f"MCP_PORT must be a number, got {env.get('MCP_PORT')!r}.") from exc
    return Settings(
        backend_url=check_backend_url(env.get("BACKEND_URL", DEFAULT_BACKEND_URL)),
        bind_host=env.get("MCP_BIND_HOST", "127.0.0.1"),
        port=port,
    )
