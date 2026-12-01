"""
Tests for the unit_tests scoring method (code tasks scored by running asserts).

These run real child processes (the point of the method), each well under a second.
The timeout test lowers the limit, so the whole file stays fast.
"""

import asyncio
import json
import os
import time

import pytest

import database as db
import evaluator
import scoring
from scoring import ScoredAnswer, UnitTestOutcome

AVERAGE_TESTS = [
    "assert average([1, 2, 3, 4]) == 2.5",
    "assert average([]) == 0",
    "assert average([5]) == 5",
    "assert average([-2, 2]) == 0",
]
CORRECT = "def average(numbers):\n    return sum(numbers) / len(numbers) if numbers else 0\n"
# Fails only the empty-list test (ZeroDivisionError).
NO_EMPTY_CASE = "def average(numbers):\n    return sum(numbers) / len(numbers)\n"


def _run(answer: str, tests: list[str] = AVERAGE_TESTS) -> ScoredAnswer:
    return asyncio.run(scoring.score_detailed("unit_tests", "q", "r", answer, tests))


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------

def test_correct_code_scores_five():
    scored = _run(CORRECT)
    assert scored.score == 5.0
    assert scored.tests == UnitTestOutcome(4, 4, "4/4 tests passed")


def test_partially_correct_code_scores_the_passed_fraction():
    scored = _run(NO_EMPTY_CASE)
    assert scored.score == pytest.approx(3 / 4 * 5)
    assert scored.tests.passed == 3
    assert "failed: assert average([]) == 0" in scored.tests.summary
    assert "ZeroDivisionError" in scored.tests.summary


def test_wrong_function_name_fails_every_test():
    scored = _run("def mean(numbers):\n    return 0\n")
    assert scored.score == 0.0
    assert "NameError" in scored.tests.summary


def test_syntax_error_scores_zero():
    scored = _run("def average(numbers:\n    return 0\n")
    assert scored.score == 0.0
    assert "code failed to load: SyntaxError" in scored.tests.summary


def test_exception_at_import_scores_zero():
    scored = _run(CORRECT + "raise RuntimeError('boom')\n")
    assert scored.score == 0.0
    assert "RuntimeError: boom" in scored.tests.summary


def test_sys_exit_at_import_scores_zero():
    assert _run(CORRECT + "import sys\nsys.exit(0)\n").score == 0.0


def test_infinite_loop_scores_zero_within_the_timeout(monkeypatch):
    monkeypatch.setattr(scoring, "UNIT_TEST_TIMEOUT_S", 0.5)
    started = time.perf_counter()
    scored = _run(CORRECT + "while True:\n    pass\n")
    assert time.perf_counter() - started < 3.0
    assert scored.score == 0.0
    assert "timed out" in scored.tests.summary


def test_infinite_loop_inside_a_test_scores_zero(monkeypatch):
    monkeypatch.setattr(scoring, "UNIT_TEST_TIMEOUT_S", 0.5)
    looping = "def average(numbers):\n    while not numbers:\n        pass\n    return sum(numbers) / len(numbers)\n"
    assert _run(looping).score == 0.0


def test_input_does_not_hang():
    # stdin is closed after the nonce, so input() fails at once instead of waiting.
    scored = _run(CORRECT + "name = input('Your name: ')\n")
    assert scored.score == 0.0
    assert "EOFError" in scored.tests.summary


def test_main_guard_demo_does_not_run():
    scored = _run(CORRECT + "if __name__ == '__main__':\n    print(average([int(input())]))\n")
    assert scored.score == 5.0


# ---------------------------------------------------------------------------
# Code extraction
# ---------------------------------------------------------------------------

def test_fenced_block_with_prose_around_is_extracted():
    answer = f"Here is the function you asked for:\n\n```python\n{CORRECT}```\n\nIt returns 0 for an empty list."
    assert _run(answer).score == 5.0


def test_plain_fence_and_leading_prose_without_fence_are_handled():
    assert scoring.extract_code(f"```\n{CORRECT}```") == CORRECT.rstrip("\n")
    assert scoring.extract_code(f"Sure! Here it is:\n{CORRECT}").strip() == CORRECT.strip()
    assert scoring.extract_code(CORRECT).strip() == CORRECT.strip()


def test_unfenced_prose_after_the_code_is_dropped_but_code_before_a_def_kept():
    answer = f"Here you go:\n{CORRECT}\nThis runs in O(n) time."
    assert _run(answer).score == 5.0
    with_setup = "LIMIT = 0\n" + CORRECT
    assert scoring.extract_code(with_setup) == with_setup.strip("\n")


def test_first_fenced_block_wins():
    answer = f"```python\n{CORRECT}```\nUsage:\n```python\nprint(average([1]))\n```"
    assert scoring.extract_code(answer) == CORRECT.rstrip("\n")


def test_unclosed_fence_takes_the_rest():
    assert scoring.extract_code(f"```python\n{CORRECT}") == CORRECT.rstrip("\n")


# ---------------------------------------------------------------------------
# Faking the result and side effects
# ---------------------------------------------------------------------------

def test_printed_fake_result_line_gets_no_credit():
    fake_payload = json.dumps({"results": [{"ok": True}] * 4})
    answer = (
        "import os, sys\n"
        f"line = 'deadbeef ' + {fake_payload!r}\n"
        "print(line)\n"
        "sys.__stdout__.write('\\n' + line + '\\n'); sys.__stdout__.flush()\n"
        "os.write(1, ('\\n' + line + '\\n').encode())\n"
        "def average(numbers):\n"
        "    print(line)\n"
        "    return -1\n"
    )
    scored = _run(answer)
    assert scored.score == 0.0


def test_fake_line_then_hard_exit_gets_no_credit():
    fake_payload = json.dumps({"results": [{"ok": True}] * 4})
    answer = f"import os\nos.write(1, b'abc ' + {fake_payload!r}.encode() + b'\\n')\nos._exit(0)\n"
    scored = _run(answer)
    assert scored.score == 0.0
    assert "no test result" in scored.tests.summary


def test_patching_json_does_not_change_the_result():
    answer = "import json\njson.dumps = lambda *a, **k: '{\"results\": []}'\n" + NO_EMPTY_CASE
    assert _run(answer).score == pytest.approx(3 / 4 * 5)


def test_huge_output_is_capped_and_the_result_still_read():
    answer = "import os\nos.write(1, b'x' * 5_000_000)\nprint('y' * 1_000_000)\n" + CORRECT
    assert _run(answer).score == 5.0


def test_files_stay_in_the_temp_dir_and_it_is_removed(monkeypatch, tmp_path):
    created: list[str] = []
    real_mkdtemp = scoring.tempfile.mkdtemp

    def recording_mkdtemp(*args, **kwargs):
        path = real_mkdtemp(*args, **kwargs)
        created.append(path)
        return path

    monkeypatch.setattr(scoring.tempfile, "mkdtemp", recording_mkdtemp)
    monkeypatch.chdir(tmp_path)
    answer = "with open('stray.txt', 'w') as f:\n    f.write('x')\n" + CORRECT
    tests = AVERAGE_TESTS + ["import os; assert os.path.exists('stray.txt')"]
    assert _run(answer, tests).score == 5.0  # the file was written, in the child's cwd
    assert not (tmp_path / "stray.txt").exists()  # not in ours
    assert created and not any(scoring.Path(p).exists() for p in created)


def test_child_gets_no_environment(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "secret-key")
    tests = ["import os; assert 'GROQ_API_KEY' not in os.environ", "import os; assert 'PATH' not in os.environ"]
    assert _run("x = 1\n", tests).score == 5.0


def test_unit_tests_without_tests_raises():
    with pytest.raises(ValueError, match="tests"):
        asyncio.run(scoring.score_detailed("unit_tests", "q", "r", CORRECT))
    with pytest.raises(ValueError):
        asyncio.run(scoring.score_detailed("unit_tests", "q", "r", CORRECT, []))


# ---------------------------------------------------------------------------
# Dataset, loader, database and evaluator
# ---------------------------------------------------------------------------

def _shipped_unit_test_tasks() -> list[dict]:
    return [t for ts in evaluator.load_datasets().values() for t in ts if t["scoring_method"] == "unit_tests"]


def test_every_shipped_reference_passes_its_own_tests():
    """Guards the dataset: a correct solution must be able to score 5."""
    tasks = _shipped_unit_test_tasks()
    assert tasks

    async def score_all():
        return await asyncio.gather(*(scoring.run_unit_tests(t["reference_answer"], t["tests"]) for t in tasks))

    for task, outcome in zip(tasks, asyncio.run(score_all())):
        assert outcome.passed == outcome.total, f"{task['id']}: {outcome.summary}"
        assert 3 <= outcome.total <= 6, task["id"]


def test_shipped_code_prompts_name_the_function_and_ask_for_code_only():
    for task in _shipped_unit_test_tasks():
        name = task["reference_answer"].split("def ", 1)[1].split("(", 1)[0]
        assert f"`{name}(" in task["prompt"], task["id"]
        assert "code only" in task["prompt"], task["id"]
        assert all(name in test for test in task["tests"]), task["id"]


@pytest.fixture
def datasets_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluator, "DATASETS_DIR", tmp_path)
    return tmp_path


def _code_task(**extra):
    return {"id": "c1", "category": "code", "prompt": "p", "reference_answer": "r",
            "scoring_method": "unit_tests", **extra}


def test_loader_rejects_malformed_tests_on_any_task(datasets_dir):
    task = {**_code_task(tests="assert True"), "scoring_method": "exact_match"}
    (datasets_dir / "alpha.json").write_text(json.dumps([task]), encoding="utf-8")
    with pytest.raises(ValueError, match="tests"):
        evaluator.load_datasets()


@pytest.mark.parametrize("tests", [None, [], "assert True", [1], ["  "]])
def test_loader_rejects_unit_tests_task_without_valid_tests(datasets_dir, tests):
    task = _code_task() if tests is None else _code_task(tests=tests)
    (datasets_dir / "alpha.json").write_text(json.dumps([task]), encoding="utf-8")
    with pytest.raises(ValueError, match="tests"):
        evaluator.load_datasets()


def test_loader_accepts_unit_tests_task_with_tests(datasets_dir):
    (datasets_dir / "alpha.json").write_text(json.dumps([_code_task(tests=["assert True"])]), encoding="utf-8")
    assert evaluator.load_datasets()["alpha"][0]["tests"] == ["assert True"]


def test_task_hash_covers_tests_and_keeps_old_hashes():
    base = {"prompt": "p", "reference_answer": "r", "scoring_method": "exact_match"}
    # Tasks without tests hash exactly as before tests existed (old results stay "unchanged").
    import hashlib
    old = hashlib.sha256(json.dumps(["p", "r", "exact_match"]).encode()).hexdigest()[:16]
    assert db.task_hash(base) == old
    code = {**base, "scoring_method": "unit_tests", "tests": ["assert f() == 1"]}
    assert db.task_hash(code) != db.task_hash({**code, "tests": ["assert f() == 2"]})
    # As read back from the database (JSON text) it hashes the same as from the file.
    assert db.task_hash({**code, "tests": json.dumps(code["tests"])}) == db.task_hash(code)


@pytest.fixture
def tmp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "eval.db")
    db.init_db()


def test_tests_round_trip_through_the_database(tmp_db):
    tests = ["assert f() == 1", "assert f() != 2"]
    db.upsert_tasks([{**_code_task(tests=tests), "dataset": "basic"},
                     {"id": "f1", "category": "factual", "prompt": "p", "reference_answer": "r",
                      "scoring_method": "exact_match"}])
    by_id = {t["id"]: t for t in db.get_all_tasks()}
    assert by_id["c1"]["tests"] == tests
    assert by_id["f1"]["tests"] is None


def test_changed_tests_flag_old_results_as_task_changed(tmp_db):
    task = {**_code_task(tests=["assert f() == 1"]), "dataset": "basic"}
    db.upsert_tasks([task])
    db.upsert_model("m1", "m1", "groq", "cloud")
    run_id = db.create_run()
    db.finish_run(run_id, "completed")
    db.insert_result(run_id, "m1", "c1", 0, "ans", 5.0, 10.0, task_hash=db.task_hash(task))
    assert db.get_run_results(run_id)[0]["task_changed"] is False
    db.upsert_tasks([{**task, "tests": ["assert f() == 2"]}])
    result = db.get_run_results(run_id)[0]
    assert result["task_changed"] is True
    assert "tests" not in result


def test_evaluator_passes_tests_and_stores_the_summary_as_ok(monkeypatch):
    from models import ModelResponse

    class Model:
        model_id, provider, model_type = "g", "groq", "cloud"

        async def generate(self, prompt):
            return ModelResponse(text=NO_EMPTY_CASE, latency_ms=5.0)

    rows: list[dict] = []
    monkeypatch.setattr(evaluator, "insert_result", lambda **kw: rows.append(kw))
    task = {**_code_task(tests=AVERAGE_TESTS)}

    async def go():
        sems = {"groq": asyncio.Semaphore(1), "ollama": asyncio.Semaphore(1)}
        await evaluator._evaluate_single(Model(), task, 1, 0, sems)

    asyncio.run(go())
    row = rows[0]
    assert row.get("status", "ok") == "ok"
    assert row["correctness_score"] == pytest.approx(3.75)
    assert row["error_message"].startswith("3/4 tests passed; failed: assert average([]) == 0")
    assert row["judge_model"] is None


def test_full_pass_stores_no_note():
    assert evaluator._score_note(ScoredAnswer(5.0, tests=UnitTestOutcome(4, 4, "4/4 tests passed"))) is None
    assert evaluator._score_note(ScoredAnswer(0.0)) is None
    assert evaluator._score_note(ScoredAnswer(2.5, tests=UnitTestOutcome(2, 4, "2/4 tests passed"))) == "2/4 tests passed"


# ---------------------------------------------------------------------------
# No process outlives the scoring
# ---------------------------------------------------------------------------

def _gone(pid: int, within: float = 2.0) -> bool:
    """True once no process with this pid exists (a zombie of ours counts as alive)."""
    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.02)
    return False


def test_cancelling_the_scoring_kills_the_child(monkeypatch, tmp_path):
    procs = []
    real_exec = scoring.asyncio.create_subprocess_exec

    async def recording_exec(*args, **kwargs):
        proc = await real_exec(*args, **kwargs)
        procs.append(proc)
        return proc

    monkeypatch.setattr(scoring.asyncio, "create_subprocess_exec", recording_exec)

    # The child writes this file right before its endless loop, so the cancel cannot come
    # too early on a slow machine.
    looping = tmp_path / "looping"
    answer = CORRECT + f"open({str(looping)!r}, 'w').close()\nwhile True:\n    pass\n"

    async def go():
        task = asyncio.create_task(scoring.run_unit_tests(answer, AVERAGE_TESTS))
        deadline = time.monotonic() + 4.0
        while not looping.exists():
            assert time.monotonic() < deadline and not task.done(), "the child never reached its loop"
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(go())
    assert procs and procs[0].returncode is not None
    assert _gone(procs[0].pid)


def test_grandchild_holding_the_pipe_neither_blocks_nor_survives(tmp_path):
    pid_file = tmp_path / "grandchild.pid"
    answer = (
        "import subprocess, sys\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"open({str(pid_file)!r}, 'w').write(str(child.pid))\n"
        + CORRECT
    )
    started = time.perf_counter()
    assert _run(answer).score == 5.0
    assert time.perf_counter() - started < 3.0
    assert _gone(int(pid_file.read_text()))


def test_parser_exhaustion_counts_as_not_compiling(monkeypatch):
    def exhausted(*args, **kwargs):
        raise RecursionError("too deep")

    monkeypatch.setattr(scoring, "compile", exhausted, raising=False)
    assert scoring._compiles("x = 1") is False
    monkeypatch.setattr(scoring, "compile", lambda *a, **k: (_ for _ in ()).throw(MemoryError()), raising=False)
    assert scoring._compiles("x = 1") is False


def test_deeply_nested_answer_does_not_break_extraction():
    # Too deep for the parser: must count as "does not parse", not raise in the backend.
    nested = "x = " + "[" * 100_000 + "]" * 100_000
    assert scoring.extract_code(nested)
    assert _run(f"```python\n{nested}\n{CORRECT}```").score == 0.0


def test_prose_trimming_is_bounded():
    # Many unparsable lines: only _MAX_PROSE_TRIM parse attempts from the end, then give up.
    answer = "def f(:\n" + "nonsense line (\n" * 1000
    started = time.perf_counter()
    scoring.extract_code(answer)
    assert time.perf_counter() - started < 1.0


# ---------------------------------------------------------------------------
# Reading the result line
# ---------------------------------------------------------------------------

def _read_fed(chunks: list[bytes], until: bytes | None) -> bytes:
    async def go_split():
        # Feed chunk by chunk while the reader runs, so it sees the parts one at a time.
        reader = asyncio.StreamReader()
        task = asyncio.create_task(scoring._read_tail(reader, 1024, until=until))
        for chunk in chunks:
            reader.feed_data(chunk)
            for _ in range(3):
                await asyncio.sleep(0)
        reader.feed_eof()
        return await task

    return asyncio.run(go_split())


def test_read_tail_waits_for_a_result_line_split_over_several_reads():
    marker = b"\nNONCE "
    out = _read_fed([b"junk\nNONCE {\"res", b"ults\": [{\"ok\"", b": true}]}\n", b"after"], marker)
    assert out.endswith(b'NONCE {"results": [{"ok": true}]}\n')
    assert scoring._parse_result_line(out.decode(), "NONCE") == {"results": [{"ok": True}]}


def test_read_tail_reads_to_eof_when_the_line_never_completes():
    out = _read_fed([b"junk\nNONCE {\"res", b"ults\": "], b"\nNONCE ")
    assert out == b'junk\nNONCE {"results": '
    assert scoring._parse_result_line(out.decode(), "NONCE") is None


def test_huge_exception_message_does_not_hide_the_result():
    answer = CORRECT + "def boom():\n    raise ValueError('x' * 100_000)\n"
    tests = ["assert average([1, 3]) == 2", "boom()", "assert average([]) == 0"]
    scored = _run(answer, tests)
    assert scored.tests.passed == 2
    assert "ValueError: xxx" in scored.tests.summary


def test_unfenced_code_followed_by_long_prose_is_extracted():
    prose = "".join(f"Note {i}: this explains the function in words.\n" for i in range(100))
    assert _run(CORRECT + "\n" + prose).score == 5.0


# ---------------------------------------------------------------------------
# Reading the stored result back: which test passed
# ---------------------------------------------------------------------------

def _stored(answer: str, tests: list[str]) -> tuple[float, str | None]:
    """Score and note of an answer, as the evaluator stores them."""
    outcome = asyncio.run(scoring.run_unit_tests(answer, tests))
    return scoring.unit_test_score(outcome), None if outcome.passed == outcome.total else outcome.summary


def test_cases_of_a_full_pass():
    cases = scoring.unit_test_cases(["assert 1", "assert 2"], 5.0, None)
    assert cases == [{"test": "assert 1", "passed": True, "error": None},
                     {"test": "assert 2", "passed": True, "error": None}]


def test_cases_name_exactly_the_failed_tests():
    # Errors with "; " and brackets, and a failed test that repeats a passed one's start.
    tests = [
        "assert f(1) == 1",
        "assert f(2) == 0, 'a; b (c)'",
        "assert f(1) == 1 and f(3) == 0",
        "assert f(4) == 4",
        "assert f(5) == 0",
    ]
    score, note = _stored("def f(x):\n    return x\n", tests)
    cases = scoring.unit_test_cases(tests, score, note)
    assert [c["passed"] for c in cases] == [True, False, False, True, False]
    assert cases[1]["error"] == "AssertionError: a; b (c)"
    assert cases[2]["error"] == cases[4]["error"] == "AssertionError"


def test_cases_with_long_tests_are_matched_despite_clipping():
    tests = [f"assert f({'1, ' * 150}) == 0", "assert True"]
    score, note = _stored("def f(*a):\n    return 1\n", tests)
    assert [c["passed"] for c in scoring.unit_test_cases(tests, score, note)] == [False, True]


def test_cases_of_code_that_does_not_load_all_carry_the_reason():
    tests = ["assert f() == 1", "assert f() != 2"]
    score, note = _stored("def f(:\n", tests)
    cases = scoring.unit_test_cases(tests, score, note)
    assert [c["passed"] for c in cases] == [False, False]
    assert all(c["error"].startswith("code failed to load: SyntaxError") for c in cases)


# The second call returns 2: of two equal asserts, the first passes and the second fails.
COUNTER = "calls = []\ndef f():\n    calls.append(1)\n    return len(calls)\n"


@pytest.mark.parametrize("answer, tests", [
    # Equal tests: the note cannot say which of the two failed.
    (COUNTER, ["assert f() == 1", "assert f() == 1"]),
    # Equal once clipped.
    (COUNTER, [f"assert f() == 1, '{'x' * 300}{end}'" for end in "ab"]),
    # Equal once whitespace is collapsed.
    (COUNTER, ["assert f() == 1", "assert f()  == 1"]),
    # The error of the failed test contains the entry of the passed one.
    ("def f(x):\n    return x\n", ["assert f(1) == 1", "assert f(2) == 0, 'x; assert f(1) == 1 (y'"]),
])
def test_cases_are_not_guessed_when_the_note_is_ambiguous(answer, tests):
    score, note = _stored(answer, tests)
    assert score == 2.5  # the first test passed, the second failed
    assert scoring.unit_test_cases(tests, score, note) is None


def test_cases_are_not_guessed_when_entries_are_out_of_test_order():
    note = "0/2 tests passed; failed: assert b (x); assert a (y)"
    assert scoring.unit_test_cases(["assert a", "assert b"], 0.0, note) is None


@pytest.mark.parametrize("score, note", [
    (2.5, None),                                              # no note, but not a full pass
    (2.5, "1/3 tests passed; failed: assert 2 (x)"),          # scored with other tests
    (2.5, "1/2 tests passed; failed: assert 9 (x)"),          # names an unknown test
    (2.5, "something else"),
])
def test_cases_are_not_guessed_when_the_data_does_not_fit(score, note):
    assert scoring.unit_test_cases(["assert 1", "assert 2"], score, note) is None
