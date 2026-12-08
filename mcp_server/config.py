"""
Settings of the MCP server, read from environment variables.

The server must only ever be reachable from this machine. These settings guard that:
  BACKEND_URL       where the REST backend runs; only local hosts are accepted
  MCP_BIND_HOST     address uvicorn listens on; loopback only, unless MCP_IN_CONTAINER is set
  MCP_IN_CONTAINER  "1" inside the Docker image: there the server must listen on 0.0.0.0 so
                    Docker can forward the port (docker-compose.yml publishes it on 127.0.0.1
                    only), and the compose service name "backend" is a local host
  MCP_PORT          port the server listens on
  MCP_PUBLIC_PORT   port in the URL clients use (default MCP_PORT); the Host and Origin checks
                    expect it. Set it when docker-compose.yml maps another host port.
"""

import os
from dataclasses import dataclass
from urllib.parse import urlsplit

LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
# Only a local name inside the compose network. On the host, DNS could resolve it to
# another machine (a search domain turns it into backend.<company domain>).
COMPOSE_BACKEND_HOST = "backend"

DEFAULT_BACKEND_URL = "http://127.0.0.1:8000"
DEFAULT_PORT = 8001


class ConfigError(ValueError):
    """A setting that would make the server reachable from outside, or is malformed."""


@dataclass(frozen=True)
class Settings:
    backend_url: str
    bind_host: str
    port: int
    public_port: int

    @property
    def allowed_hosts(self) -> list[str]:
        """Host header values a request may carry. Anything else is a DNS rebinding attempt."""
        return [f"127.0.0.1:{self.public_port}", f"localhost:{self.public_port}", f"[::1]:{self.public_port}"]

    @property
    def allowed_origins(self) -> list[str]:
        """Origin header values a request may carry. Requests without an Origin are allowed."""
        return [f"http://{host}" for host in self.allowed_hosts]


def check_backend_url(url: str, in_container: bool = False) -> str:
    """The URL without a trailing slash, or ConfigError if it does not point to a local host."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ConfigError(f"BACKEND_URL must be an http(s) URL, got {url!r}.")
    allowed = LOOPBACK_HOSTS | ({COMPOSE_BACKEND_HOST} if in_container else set())
    if parts.hostname not in allowed:
        raise ConfigError(f"BACKEND_URL must point to a local host ({', '.join(sorted(allowed))}), "
                          f"got {parts.hostname!r}.")
    return url.rstrip("/")


def check_bind_host(host: str, in_container: bool = False) -> str:
    """
    The bind address, or ConfigError if it would open the server to the network. The Host
    check stops browsers only: any other program on the network can send a matching Host.
    """
    if host in LOOPBACK_HOSTS or (in_container and host == "0.0.0.0"):
        return host
    raise ConfigError(f"MCP_BIND_HOST must be a loopback address (127.0.0.1, localhost, ::1), got {host!r}. "
                      "Inside the Docker image MCP_IN_CONTAINER=1 also allows 0.0.0.0.")


def _port(env: dict[str, str], name: str, default: int) -> int:
    try:
        return int(env.get(name, default))
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {env.get(name)!r}.") from exc


def load_settings(env: dict[str, str] | None = None) -> Settings:
    env = dict(os.environ) if env is None else env
    in_container = env.get("MCP_IN_CONTAINER") == "1"
    port = _port(env, "MCP_PORT", DEFAULT_PORT)
    return Settings(
        backend_url=check_backend_url(env.get("BACKEND_URL", DEFAULT_BACKEND_URL), in_container),
        bind_host=check_bind_host(env.get("MCP_BIND_HOST", "127.0.0.1"), in_container),
        port=port,
        public_port=_port(env, "MCP_PUBLIC_PORT", port),
    )
