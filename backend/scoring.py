"""
Scoring methods for evaluating model answers against reference answers.

Every method returns a score on the same 0–5 scale, where 0 means "wrong" and 5 "fully right":
  - exact_match:          normalise + whole-word check → 0 or 5
  - label_match:          the whole normalised answer must be an allowed label → 0 or 5
  - embedding_similarity: cosine similarity via sentence-transformers, rescaled → 0–5
  - llm_judge:            local Ollama LLM rates correctness/completeness/clarity (1–5 each);
                          weighted, gated on correctness and rescaled → 0–5
  - unit_tests:           run the model's code against the task's asserts (pass@1, like
                          HumanEval) → passed / total × 5

Security note on unit_tests: the model's code runs in a separate Python process
(isolated mode -I, empty environment, fresh temp directory as cwd, no stdin, hard timeout,
capped output). That protects against accidents such as infinite loops, crashes, huge
output or stray files in the working directory. It is NOT a sandbox: deliberately
malicious code can still read and write files, open network connections or fake its
result (see _HARNESS). The tests also share one namespace with the model's code, so
adversarial code can game the asserts (objects whose __eq__ is always True, overriding
builtins such as abs or sorted). Acceptable for a local prototype that only runs answers of
models we chose ourselves; do not use it for untrusted input.
"""

import asyncio
import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import signal
import sys
import tempfile
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from config import JUDGE_MODEL
from ollama_client import ollama_post
from retry import attempts_for, with_retry

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

log = logging.getLogger("scoring")

# Version of the scoring formulas. A run stores it, so scores made with an older formula
# stay recognisable. Bump it whenever a formula below changes.
# v1: judge = plain average of 1–5 criteria, embedding = raw cosine × 5.
# v2: common 0–5 floor, weighted + gated judge, embedding rescaled from EMBED_FLOOR.
# v3: code tasks scored by unit tests.
# v4: summaries scored by the LLM judge instead of embedding similarity.
SCORING_VERSION = 4

SCORING_METHODS = ("exact_match", "label_match", "embedding_similarity", "llm_judge", "unit_tests")


class JudgeError(Exception):
    """The LLM judge could not produce a valid score (call failed or output unusable)."""

    def __init__(self, message: str, raw: str | None = None):
        super().__init__(message)
        self.raw = raw  # the judge's raw output, if the call got that far


@dataclass
class JudgeResult:
    """One judge verdict: the three criteria (1–5), the combined 0–5 score, and the reasoning."""
    score: float
    correctness: float
    completeness: float
    clarity: float
    reasoning: str | None
    model: str
    raw: str


@dataclass
class UnitTestOutcome:
    """Outcome of one unit_tests scoring: how many asserts passed and a short summary."""
    passed: int
    total: int
    summary: str  # e.g. "3/4 tests passed; failed: assert average([]) == 0 (ZeroDivisionError: ...)"


@dataclass
class ScoredAnswer:
    """A score plus the details of the method: the judge's verdict (llm_judge) or the
    test outcome (unit_tests)."""
    score: float
    judge: JudgeResult | None = None
    tests: UnitTestOutcome | None = None


# ---------------------------------------------------------------------------
# Exact match
# ---------------------------------------------------------------------------

def _normalise(text: str) -> str:
    """Lowercase, join digit groups ("299 792 458"), collapse whitespace, strip punctuation."""
    text = text.lower().strip()
    text = re.sub(r"(?<=\d)[ ,](?=\d{3}(?!\d))", "", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text


def exact_match(reference: str, model_answer: str) -> float:
    """
    Return 5.0 if the reference occurs in the answer as whole words, else 0.0.
    The reference may list alternatives separated by "|" (e.g. "8|eight"); one hit is enough.
    Whole-word matching stops short references like "Au" from hitting inside "because".
    """
    answer = _normalise(model_answer)
    refs = [r for r in (_normalise(a) for a in reference.split("|")) if r]
    if not refs:
        return 5.0  # empty reference matches everything
    for ref in refs:
        if re.search(rf"(?<!\w){re.escape(ref)}(?!\w)", answer):
            return 5.0
    return 0.0


def label_match(reference: str, model_answer: str) -> float:
    """
    Return 5.0 only if the whole normalised answer is one of the allowed labels ("|"-separated).
    For classification: unlike exact_match, an answer that names several labels
    ("not payments but fraud") does not count as a hit.
    """
    def norm(text: str) -> str:
        # "account_access", "Account access" and "account-access." are the same label
        return _normalise(text.replace("_", " ").replace("-", " "))

    allowed = {r for r in (norm(a) for a in reference.split("|")) if r}
    return 5.0 if norm(model_answer) in allowed else 0.0


# ---------------------------------------------------------------------------
# Embedding similarity
# ---------------------------------------------------------------------------

# Embedding runs in worker threads (see score()). One call at a time: it keeps CPU use
# predictable and makes the first model load happen only once.
_embed_lock = threading.Lock()


@lru_cache(maxsize=1)
def _get_embedder() -> "SentenceTransformer":
    # Imported here, not at module level: it pulls in torch, which takes seconds to load.
    # Importing scoring (e.g. for SCORING_VERSION) stays cheap that way.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("all-MiniLM-L6-v2")


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


# Cosine similarity that counts as "no match". MiniLM gives unrelated English sentences
# a cosine of roughly 0.0–0.3, so a raw cosine × 5 would hand an off-topic answer up to
# 1.5 points. Similarities from the floor to 1 are spread over 0–5 instead.
EMBED_FLOOR = 0.3


# No shipped task uses this since summaries moved to the judge; kept for custom datasets.
def embedding_similarity(reference: str, model_answer: str) -> float:
    """Cosine similarity between sentence embeddings, rescaled from [EMBED_FLOOR, 1] to 0–5."""
    with _embed_lock:
        embedder = _get_embedder()
        vecs = embedder.encode([reference, model_answer])
    sim = _cosine_similarity(vecs[0], vecs[1])
    scaled = (sim - EMBED_FLOOR) / (1.0 - EMBED_FLOOR)
    return round(min(1.0, max(0.0, scaled)) * 5.0, 3)


# ---------------------------------------------------------------------------
# LLM-as-judge (local Ollama)
# ---------------------------------------------------------------------------

# Prompt lives in prompts/judge_prompt.txt. Path is relative to this file, so it
# resolves the same locally and inside the Docker image (COPY . . in backend/Dockerfile).
_JUDGE_PROMPT_PATH = Path(__file__).parent / "prompts" / "judge_prompt.txt"
_JUDGE_PROMPT = _JUDGE_PROMPT_PATH.read_text(encoding="utf-8")
# Fingerprint of the prompt text. A run stores it, so results made with an older prompt
# stay recognisable after the prompt is edited.
JUDGE_PROMPT_HASH = hashlib.sha256(_JUDGE_PROMPT.encode("utf-8")).hexdigest()[:16]


async def _ollama_judge_call(prompt: str) -> str:
    """Send the judge prompt to Ollama and return the raw response text."""
    payload = {
        "model": JUDGE_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "format": "json",
        "keep_alive": "30m",  # keep the judge loaded between calls
        "options": {"temperature": 0.0},
    }
    return (await ollama_post("/api/chat", payload))["message"]["content"]


async def warm_up_judge() -> None:
    """Load the judge model into memory with a one-token request (it then stays loaded)."""
    payload = {
        "model": JUDGE_MODEL,
        "messages": [{"role": "user", "content": "ok"}],
        "stream": False,
        "keep_alive": "30m",
        "options": {"num_predict": 1},
    }
    await ollama_post("/api/chat", payload)


# Correctness dominates: a clear, complete answer with wrong facts must not score well.
JUDGE_WEIGHTS = {"correctness": 0.6, "completeness": 0.25, "clarity": 0.15}
# At or below this correctness the answer is wrong or broke a rule (the prompt caps
# correctness at 2 for rule violations). The other criteria can then not lift the score.
JUDGE_CORRECTNESS_GATE = 2.0


def _criterion(data: dict[str, Any], key: str) -> float:
    """One criterion from the judge's JSON, clamped to 1–5. Missing or non-numeric is an error:
    a made-up default would put an invented score into the statistics."""
    value = data.get(key)
    try:
        if isinstance(value, bool):
            raise TypeError("bool")
        number = float(value)  # also accepts numeric strings like "4"
    except (TypeError, ValueError):
        raise ValueError(f"judge output has no numeric {key!r}: {value!r}") from None
    if number != number:  # NaN
        raise ValueError(f"judge output has no numeric {key!r}: {value!r}")
    return min(5.0, max(1.0, number))


def judge_score(correctness: float, completeness: float, clarity: float) -> float:
    """
    Combine the three 1–5 criteria into one 0–5 score.
    Weighted mean (JUDGE_WEIGHTS), capped at correctness when correctness is at or below
    the gate, then rescaled from 1–5 to 0–5 so that "completely wrong" is 0 as in exact_match.
    """
    weighted = (
        JUDGE_WEIGHTS["correctness"] * correctness
        + JUDGE_WEIGHTS["completeness"] * completeness
        + JUDGE_WEIGHTS["clarity"] * clarity
    )
    if correctness <= JUDGE_CORRECTNESS_GATE:
        weighted = min(weighted, correctness)
    return round((weighted - 1.0) / 4.0 * 5.0, 3)


async def judge(question: str, reference: str, model_answer: str) -> JudgeResult:
    """
    Use a local Ollama LLM to score the answer on correctness, completeness and clarity
    (1–5 each). The score combines them on the 0–5 scale (see judge_score).
    Raises JudgeError if the call fails or the output is not valid JSON; the error keeps
    the raw judge output when there is one. There is deliberately no fallback to another
    scoring method.
    """
    prompt = _JUDGE_PROMPT.format(
        question=question,
        reference=reference,
        model_answer=model_answer,
    )

    raw: str | None = None
    try:
        raw = await with_retry(lambda: _ollama_judge_call(prompt), attempts=attempts_for("ollama"), label="judge")
        raw = raw.strip()

        # Strip markdown code fences if present
        cleaned = re.sub(r"^```(?:json)?\s*", "", raw)
        cleaned = re.sub(r"\s*```$", "", cleaned)

        data: dict[str, Any] = json.loads(cleaned)
        correctness, completeness, clarity = (_criterion(data, key) for key in JUDGE_WEIGHTS)
        reasoning = data.get("reasoning")
        return JudgeResult(
            score=judge_score(correctness, completeness, clarity),
            correctness=correctness,
            completeness=completeness,
            clarity=clarity,
            reasoning=reasoning.strip() if isinstance(reasoning, str) and reasoning.strip() else None,
            model=JUDGE_MODEL,
            raw=raw,
        )
    except Exception as e:
        raise JudgeError(f"{type(e).__name__}: {e}", raw=raw) from e


async def llm_judge(question: str, reference: str, model_answer: str) -> float:
    """The judge's score alone (0–5). See judge() for the details."""
    return (await judge(question, reference, model_answer)).score


# ---------------------------------------------------------------------------
# Unit tests (code tasks)
# ---------------------------------------------------------------------------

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
# Max characters of a test or an error message in the summary.
_SUMMARY_ITEM_CHARS = 200
# Starts the list of failed tests in the summary (written and read back, see unit_test_cases).
_FAILED_MARK = "; failed: "

# Runs inside the child process. It reads the nonce from stdin before the model's code
# runs, so the code cannot see it in argv, the environment or the files. The result
# line carries the nonce; a line the model's code prints itself is ignored because it
# lacks it. Prototype-level only: code that inspects the harness's frames or memory
# (sys._getframe, gc) can still find the nonce.
_HARNESS = r'''
import json, sys

def _main():
    nonce = sys.stdin.readline().strip()
    # Bound before the model's code runs, so patching json or sys later does not
    # change how the result is written.
    real_stdout, dumps = sys.stdout, json.dumps

    class _Discard:
        """Prints of the model's code go nowhere: only the result line reaches stdout."""
        def write(self, text):
            return len(text)
        def flush(self):
            pass

    def emit(payload):
        real_stdout.write("\n" + nonce + " " + dumps(payload) + "\n")
        real_stdout.flush()

    def describe(exc):
        # Clipped, so a huge exception message cannot push the result line past the
        # parent's output limit.
        try:
            text = str(exc)[:500]
        except BaseException:  # a broken __str__ of the model's own exception class
            text = "<unprintable>"
        return type(exc).__name__ + (": " + text if text else "")

    with open("answer.py", encoding="utf-8") as f:
        source = f.read()
    with open("tests.json", encoding="utf-8") as f:
        tests = json.load(f)

    # Not "__main__": a demo under `if __name__ == "__main__":` (often with input()) must not run.
    namespace = {"__name__": "answer"}
    sys.stdout = _Discard()
    try:
        exec(compile(source, "answer.py", "exec"), namespace)
    except BaseException as exc:  # also SystemExit / KeyboardInterrupt raised by the code
        sys.stdout = real_stdout
        emit({"load_error": describe(exc)})
        return

    results = []
    for test in tests:
        try:
            exec(compile(test, "test", "exec"), namespace)
            results.append({"ok": True})
        except BaseException as exc:
            results.append({"ok": False, "error": describe(exc)})
    sys.stdout = real_stdout
    emit({"results": results})

_main()
'''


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


def _clip(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _SUMMARY_ITEM_CHARS else text[: _SUMMARY_ITEM_CHARS - 1] + "…"


def _summarise(tests: list[str], results: list[dict[str, Any]]) -> UnitTestOutcome:
    """Count passed tests and name the failed ones with their error."""
    passed = sum(1 for r in results if r.get("ok") is True)
    failed = [
        f"{_clip(test)} ({_clip(str(r.get('error', 'failed')))})"
        for test, r in zip(tests, results)
        if r.get("ok") is not True
    ]
    summary = f"{passed}/{len(tests)} tests passed"
    if failed:
        summary += _FAILED_MARK + "; ".join(failed)
    return UnitTestOutcome(passed=passed, total=len(tests), summary=summary)


def unit_test_cases(tests: list[str], score: float, note: str | None) -> list[dict[str, Any]] | None:
    """
    Which test of a stored unit_tests result passed: one {test, passed, error} per test,
    read back from the score and the note (the summary of a result with a failed test;
    None when all passed). `tests` must be the ones the result was scored with.
    None when score, note and tests do not fit together or allow more than one reading,
    rather than a guess.
    """
    total = len(tests)
    passed = round(score / 5.0 * total)
    if note is None:
        if passed != total:
            return None
        return [{"test": t, "passed": True, "error": None} for t in tests]
    prefix = f"{passed}/{total} tests passed"
    if not note.startswith(prefix + "; "):
        return None
    if not note.startswith(prefix + _FAILED_MARK):
        # No test ran at all (timeout, code that does not load, ...): the reason fits all.
        reason = note[len(prefix) + 2:]
        return [{"test": t, "passed": False, "error": reason} for t in tests] if passed == 0 else None

    # The failed tests are listed in test order as "<test> (<error>)", joined by "; ". Every
    # failed test is therefore in the note, but its text can also turn up there otherwise:
    # as the entry of an equal-looking test, or inside an error message. So the note is only
    # read when one answer is possible: exactly as many tests appear in it as have failed
    # (then these are the failed ones), each once, and in test order.
    body = "; " + note[len(prefix + _FAILED_MARK):]
    found: list[tuple[int, int, int]] = []  # (test index, start of entry, start of error)
    for index, test in enumerate(tests):
        marker = f"; {_clip(test)} ("
        start = body.find(marker)
        if start < 0:
            continue
        if body.find(marker, start + 1) >= 0:
            return None
        found.append((index, start, start + len(marker)))
    starts = [start for _, start, _ in found]
    if len(found) != total - passed or starts != sorted(starts):
        return None
    errors = {}
    for n, (index, _, error_start) in enumerate(found):
        end = found[n + 1][1] if n + 1 < len(found) else len(body)
        errors[index] = body[error_start:end].removesuffix(")")
    return [{"test": t, "passed": i not in errors, "error": errors.get(i)} for i, t in enumerate(tests)]


async def run_unit_tests(model_answer: str, tests: list[str]) -> UnitTestOutcome:
    """
    Run the code in the answer against the asserts in `tests`, each on its own, in a fresh
    Python process (see the security note at the top). A failing assert costs that test
    only; code that does not load, a timeout or a missing result line count as 0 passed.
    """
    if not tests:
        raise ValueError("unit_tests needs at least one test")
    total = len(tests)
    nonce = secrets.token_hex(16)
    tmpdir = tempfile.mkdtemp(prefix="llm_eval_tests_")
    try:
        # Parsing a large answer can take a while: keep it off the event loop.
        code = await asyncio.to_thread(extract_code, model_answer)
        Path(tmpdir, "answer.py").write_text(code, encoding="utf-8")
        Path(tmpdir, "tests.json").write_text(json.dumps(tests), encoding="utf-8")
        script = Path(tmpdir, "harness.py")
        script.write_text(_HARNESS, encoding="utf-8")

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
            return UnitTestOutcome(0, total, f"0/{total} tests passed; timed out after {UNIT_TEST_TIMEOUT_S:g}s")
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
            return UnitTestOutcome(0, total, f"0/{total} tests passed; no test result ({_clip(tail[0])})")
        if "load_error" in payload:
            reason = _clip(str(payload["load_error"]))
            return UnitTestOutcome(0, total, f"0/{total} tests passed; code failed to load: {reason}")
        results = payload.get("results")
        if not isinstance(results, list) or len(results) != total:
            return UnitTestOutcome(0, total, f"0/{total} tests passed; malformed test result")
        return _summarise(tests, [r if isinstance(r, dict) else {} for r in results])
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def unit_test_score(result: UnitTestOutcome) -> float:
    """passed / total on the common 0–5 scale."""
    return round(result.passed / result.total * 5.0, 3) if result.total else 0.0


# ---------------------------------------------------------------------------
# Unified dispatcher
# ---------------------------------------------------------------------------

async def score_detailed(
    method: str,
    question: str,
    reference: str,
    model_answer: str,
    tests: list[str] | None = None,
) -> ScoredAnswer:
    """
    Dispatch to the correct scoring method. The score is always a float in [0, 5].
    For llm_judge the judge's details come along, for unit_tests the test outcome.
    `tests` (asserts as source lines) is needed by unit_tests only.
    """
    if method == "exact_match":
        return ScoredAnswer(exact_match(reference, model_answer))
    elif method == "label_match":
        return ScoredAnswer(label_match(reference, model_answer))
    elif method == "embedding_similarity":
        # CPU-bound and synchronous: run it off the event loop so other calls keep going.
        return ScoredAnswer(await asyncio.to_thread(embedding_similarity, reference, model_answer))
    elif method == "llm_judge":
        result = await judge(question, reference, model_answer)
        return ScoredAnswer(result.score, result)
    elif method == "unit_tests":
        if not tests:
            raise ValueError("Scoring method 'unit_tests' needs a non-empty list of tests")
        outcome = await run_unit_tests(model_answer, tests)
        return ScoredAnswer(unit_test_score(outcome), tests=outcome)
    else:
        raise ValueError(f"Unknown scoring method: {method!r}")


async def score(
    method: str,
    question: str,
    reference: str,
    model_answer: str,
    tests: list[str] | None = None,
) -> float:
    """Like score_detailed, but only the score."""
    return (await score_detailed(method, question, reference, model_answer, tests)).score
