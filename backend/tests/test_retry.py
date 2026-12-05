"""
Tests for retry.py. No network and no real sleeping: sleep is replaced by a recorder.
"""

import asyncio

import httpx
import pytest

from retry import attempts_for, is_retryable, retry_after_seconds, with_retry


def _http_error(status, headers=None):
    request = httpx.Request("POST", "http://test")
    response = httpx.Response(status, request=request, headers=headers or {})
    return httpx.HTTPStatusError("boom", request=request, response=response)


class Flaky:
    """Raises the given errors in order, then returns 'ok'."""

    def __init__(self, *errors):
        self.errors = list(errors)
        self.calls = 0

    async def __call__(self):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return "ok"


def _run(func, **kwargs):
    delays: list[float] = []

    async def fake_sleep(d):
        delays.append(d)

    result = asyncio.run(with_retry(func, sleep=fake_sleep, **kwargs))
    return result, delays


def test_success_needs_no_retry():
    f = Flaky()
    result, delays = _run(f)
    assert (result, f.calls, delays) == ("ok", 1, [])


def test_429_is_retried_with_exponential_backoff():
    f = Flaky(_http_error(429), _http_error(429))
    result, delays = _run(f)
    assert result == "ok"
    assert f.calls == 3
    assert delays == [2.0, 4.0]


def test_retry_after_header_sets_the_wait():
    f = Flaky(_http_error(429, {"retry-after": "7"}))
    _, delays = _run(f)
    assert delays == [7.0]


def test_wait_is_capped_at_max_delay():
    f = Flaky(_http_error(429, {"retry-after": "500"}))
    _, delays = _run(f, max_delay=60.0)
    assert delays == [60.0]


def test_gives_up_after_all_attempts_and_raises_last_error():
    f = Flaky(*[_http_error(503) for _ in range(10)])
    with pytest.raises(httpx.HTTPStatusError):
        _run(f, attempts=4)
    assert f.calls == 4


def test_non_transient_4xx_is_not_retried():
    f = Flaky(_http_error(401))
    with pytest.raises(httpx.HTTPStatusError):
        _run(f)
    assert f.calls == 1


def test_unknown_exception_is_not_retried():
    f = Flaky(ValueError("bad"))
    with pytest.raises(ValueError):
        _run(f)
    assert f.calls == 1


def test_timeout_is_retried():
    f = Flaky(httpx.ReadTimeout("slow"))
    result, delays = _run(f)
    assert result == "ok" and delays == [2.0]


def test_is_retryable_status_codes():
    assert is_retryable(_http_error(408))
    assert is_retryable(_http_error(429))
    assert is_retryable(_http_error(500))
    assert not is_retryable(_http_error(400))
    assert not is_retryable(_http_error(404))


def test_retry_after_invalid_or_missing_is_none():
    assert retry_after_seconds(_http_error(429)) is None
    assert retry_after_seconds(_http_error(429, {"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"})) is None


def test_attempts_per_provider():
    assert attempts_for("openrouter") == 4
    assert attempts_for("ollama") == 2  # one retry only
    assert attempts_for("something-new") == 4  # default
