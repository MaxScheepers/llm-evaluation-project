"""
Retry with exponential backoff for transient API failures.

Retried: HTTP 408/429/5xx, timeouts and connection errors.
Not retried: other 4xx (bad key, unknown model) and anything else, because they
fail the same way every time. A Retry-After header, when present, sets the wait.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import TypeVar

import httpx
from groq import APIConnectionError

log = logging.getLogger("retry")

T = TypeVar("T")

DEFAULT_ATTEMPTS = 4

# Groq rate-limits (429) and usually recovers, so it gets more attempts. Ollama has no
# rate limit: a timeout there means overload or low memory, and a long retry chain would
# block the single Ollama slot (each attempt can take up to the full timeout).
ATTEMPTS_BY_PROVIDER: dict[str, int] = {"groq": 4, "ollama": 2}
DEFAULT_BASE_DELAY_S = 2.0
DEFAULT_MAX_DELAY_S = 60.0


def attempts_for(provider: str) -> int:
    """Total attempts (first try plus retries) for a provider."""
    return ATTEMPTS_BY_PROVIDER.get(provider, DEFAULT_ATTEMPTS)


def _status_code(exc: BaseException) -> int | None:
    """HTTP status of httpx and groq errors, else None."""
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    return status if isinstance(status, int) else None


def is_retryable(exc: BaseException) -> bool:
    status = _status_code(exc)
    if status is not None:
        return status in (408, 429) or status >= 500
    return isinstance(exc, (httpx.TransportError, APIConnectionError, asyncio.TimeoutError))


def retry_after_seconds(exc: BaseException) -> float | None:
    """Wait time from a Retry-After header (seconds form only), else None."""
    headers = getattr(getattr(exc, "response", None), "headers", None)
    value = headers.get("retry-after") if headers is not None else None
    try:
        return max(0.0, float(value)) if value is not None else None
    except (TypeError, ValueError):
        return None


async def with_retry(
    func: Callable[[], Awaitable[T]],
    *,
    attempts: int = DEFAULT_ATTEMPTS,
    base_delay: float = DEFAULT_BASE_DELAY_S,
    max_delay: float = DEFAULT_MAX_DELAY_S,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    label: str = "call",
) -> T:
    """Await func() up to `attempts` times. Re-raises the last error."""
    for attempt in range(1, attempts + 1):
        try:
            return await func()
        except Exception as exc:
            if attempt == attempts or not is_retryable(exc):
                raise
            delay = retry_after_seconds(exc)
            if delay is None:
                delay = base_delay * 2 ** (attempt - 1)
            delay = min(delay, max_delay)
            log.warning("%s failed (%s: %s), retry %d/%d in %.1fs",
                        label, type(exc).__name__, exc, attempt, attempts - 1, delay)
            await sleep(delay)
    raise AssertionError("unreachable")  # loop always returns or raises
