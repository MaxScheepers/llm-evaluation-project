"""
The unit_tests method: run the code in a model's answer against the task's asserts in a
separate Python process (see the security note in __init__.py).
"""

import asyncio
import json
import os
import re
import secrets
import shutil
import signal
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .base import clip

# The program of the child process.
_HARNESS_FILE = Path(__file__).parent / "harness.py"


@dataclass
class UnitTestOutcome:
    """Outcome of one unit_tests scoring: which asserts passed and a short summary."""
    passed: int
    total: int
    summary: str  # e.g. "3/4 tests passed; failed: assert average([]) == 0 (ZeroDivisionError: ...)"
    cases: list[dict[str, Any]]  # one {test, passed, error} per test, in test order


# Wall-clock limit for one answer: loading the code plus all its tests. A loop that never
# ends must not stall the run.
UNIT_TEST_TIMEOUT_S = 5.0
# Bytes of stdout / stderr kept from the child. The model's code may print a lot; the
# result line is the last one, so the tail is kept.
UNIT_TEST_OUTPUT_LIMIT = 64 * 1024
# Max trailing lines dropped while looking for parsable code in an unfenced answer. Each
# try is a full parse (well under a millisecond for answer-sized code, and it runs in a
# worker thread), so the limit only matters for pathological answers.
_MAX_PROSE_TRIM = 300


_CODE_START = re.compile(r"^(def |class |import |from |@|#|async def )")


def _compiles(source: str) -> bool:
    """True if the source parses. compile() only parses: nothing of the answer runs here."""
    try:
        compile(source, "answer.py", "exec")
    except (SyntaxError, ValueError, OverflowError, MemoryError, RecursionError):
        # Deeply nested or huge input can exhaust the parser: count it as "does not parse"
        # (the child then reports the load error and the answer scores 0).
        return False
    return True


def _strip_prose(text: str) -> str:
    """
    Unfenced answer: use it as is if it parses. Otherwise drop leading lines up to the
    first one that looks like code ("Here is the function:") and trailing lines until the
    rest parses ("It runs in O(n)."). If nothing parses, the loader reports the error.
    """
    if _compiles(text):
        return text
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if _CODE_START.match(line)), 0)
    lines = lines[start:]
    for end in range(len(lines), max(0, len(lines) - _MAX_PROSE_TRIM), -1):
        candidate = "\n".join(lines[:end])
        if _compiles(candidate):
            return candidate
    return "\n".join(lines)


def extract_code(model_answer: str) -> str:
    """
    The code part of an answer: the first ```python (or plain ```) fenced block, else the
    whole answer with surrounding prose stripped (see _strip_prose).
    """
    fence = r"```[ \t]*(?:python3|python|py)?[ \t]*\n"
    fenced = re.search(fence + r"(.*?)```", model_answer, re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced.group(1).strip("\n")
    # An opening fence without a closing one (answer cut off): take the rest.
    opened = re.search(fence + r"(.*)", model_answer, re.DOTALL | re.IGNORECASE)
    if opened:
        return opened.group(1).strip("\n")
    return _strip_prose(model_answer.strip("\n"))


async def _read_tail(stream: asyncio.StreamReader, limit: int, until: bytes | None = None) -> bytes:
    """
    Read a stream to its end but keep only the last `limit` bytes. Reading to the end
    matters: a child blocked on a full pipe would look like a timeout. With `until`, stop
    early once a complete line starting with it has arrived (the harness's result line):
    a process the model's code started may keep the pipe open long after that.
    """
    kept = b""
    while chunk := await stream.read(65536):
        kept = (kept + chunk)[-limit:]
        if until is not None:
            at = kept.rfind(until)
            # The line is complete once a newline follows the marker itself (`until` may
            # start with one, so search behind it).
            if at != -1 and b"\n" in kept[at + len(until):]:
                break
    return kept


def _kill(proc: asyncio.subprocess.Process) -> None:
    """Kill the child and anything it started (it runs in its own process group)."""
    try:
        if hasattr(os, "killpg"):
            os.killpg(proc.pid, signal.SIGKILL)
        elif proc.returncode is None:  # pragma: no cover - Windows
            proc.kill()
    except (ProcessLookupError, PermissionError):
        pass  # already gone


def _parse_result_line(stdout: str, nonce: str) -> dict[str, Any] | None:
    """The last line that starts with this run's nonce, decoded; None if there is none."""
    for line in reversed(stdout.splitlines()):
        if line.startswith(nonce + " "):
            try:
                payload = json.loads(line[len(nonce) + 1:])
            except ValueError:
                return None
            return payload if isinstance(payload, dict) else None
    return None


def _summarise(tests: list[str], results: list[dict[str, Any]]) -> UnitTestOutcome:
    """The outcome of tests that ran: each test's result and a summary naming the failed ones."""
    cases = []
    for test, result in zip(tests, results):
        passed = result.get("ok") is True
        error = None if passed else clip(str(result.get("error", "failed")))
        cases.append({"test": test, "passed": passed, "error": error})
    n_passed = sum(c["passed"] for c in cases)
    summary = f"{n_passed}/{len(tests)} tests passed"
    failed = [f"{clip(c['test'])} ({c['error']})" for c in cases if not c["passed"]]
    if failed:
        summary += "; failed: " + "; ".join(failed)
    return UnitTestOutcome(passed=n_passed, total=len(tests), summary=summary, cases=cases)


def _none_passed(tests: list[str], reason: str) -> UnitTestOutcome:
    """The outcome when no test ran (timeout, code that does not load, ...)."""
    return UnitTestOutcome(
        passed=0, total=len(tests), summary=f"0/{len(tests)} tests passed; {reason}",
        cases=[{"test": test, "passed": False, "error": reason} for test in tests],
    )


async def run_unit_tests(model_answer: str, tests: list[str]) -> UnitTestOutcome:
    """
    Run the code in the answer against the asserts in `tests`, each on its own, in a fresh
    Python process (see the security note in __init__.py). A failing assert costs that test
    only; code that does not load, a timeout or a missing result line count as 0 passed.
    """
    if not tests:
        raise ValueError("unit_tests needs at least one test")
    nonce = secrets.token_hex(16)
    tmpdir = tempfile.mkdtemp(prefix="llm_eval_tests_")
    try:
        # Parsing a large answer can take a while: keep it off the event loop.
        code = await asyncio.to_thread(extract_code, model_answer)
        Path(tmpdir, "answer.py").write_text(code, encoding="utf-8")
        Path(tmpdir, "tests.json").write_text(json.dumps(tests), encoding="utf-8")
        script = Path(tmpdir, "harness.py")
        shutil.copyfile(_HARNESS_FILE, script)

        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-I", str(script),
            cwd=tmpdir,
            env={},  # nothing inherited: no API keys, no PYTHONPATH
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,  # own process group, so a timeout kills its children too
        )
        assert proc.stdin and proc.stdout and proc.stderr

        async def communicate() -> tuple[bytes, bytes]:
            out_task = asyncio.ensure_future(
                _read_tail(proc.stdout, UNIT_TEST_OUTPUT_LIMIT, until=b"\n" + nonce.encode() + b" ")
            )
            err_task = asyncio.ensure_future(_read_tail(proc.stderr, UNIT_TEST_OUTPUT_LIMIT))
            try:
                proc.stdin.write(nonce.encode() + b"\n")
                try:
                    await proc.stdin.drain()
                except (BrokenPipeError, ConnectionResetError):
                    pass  # the child died early; its (missing) output tells the rest
                proc.stdin.close()
                out = await out_task  # end of output, or the result line is complete
                # The harness is done. A process the code started may still hold the pipes
                # open (stderr would never end): kill whatever is left of the group.
                _kill(proc)
                err = await err_task
                await proc.wait()
                return out, err
            finally:
                # Timeout or cancellation: stop the readers too (no-op if they finished).
                out_task.cancel()
                err_task.cancel()

        try:
            stdout, stderr = await asyncio.wait_for(communicate(), timeout=UNIT_TEST_TIMEOUT_S)
        except asyncio.TimeoutError:
            return _none_passed(tests, f"timed out after {UNIT_TEST_TIMEOUT_S:g}s")
        finally:
            # Timeout, cancelled run (CancelledError) or normal end: nothing may outlive
            # the scoring. The wait is shielded so a second cancellation cannot skip it;
            # the CancelledError itself propagates after this block.
            _kill(proc)
            if proc.returncode is None:
                await asyncio.shield(proc.wait())

        payload = _parse_result_line(stdout.decode("utf-8", "replace"), nonce)
        if payload is None:
            tail = stderr.decode("utf-8", "replace").strip().splitlines()[-1:] or ["no output"]
            return _none_passed(tests, f"no test result ({clip(tail[0])})")
        if "load_error" in payload:
            return _none_passed(tests, f"code failed to load: {clip(str(payload['load_error']))}")
        results = payload.get("results")
        if not isinstance(results, list) or len(results) != len(tests):
            return _none_passed(tests, "malformed test result")
        return _summarise(tests, [r if isinstance(r, dict) else {} for r in results])
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def unit_test_score(result: UnitTestOutcome) -> float:
    """passed / total on the common 0–5 scale."""
    return round(result.passed / result.total * 5.0, 3) if result.total else 0.0
