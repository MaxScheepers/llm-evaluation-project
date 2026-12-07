"""
Tests for per-provider concurrency and result status in evaluator.py.
Fake models and fake scoring only: no network, no database.
"""

import asyncio

import httpx
import pytest

import evaluator
from models import EmptyAnswerError, ModelResponse
from scoring import Extraction, JudgeError, JudgeResult, ScoredAnswer


class FakeModel:
    def __init__(self, model_id, provider, tracker, fail=None):
        self.model_id = model_id
        self.provider = provider
        self.model_type = "cloud" if provider == "openrouter" else "local"
        self.tracker = tracker
        self.fail = fail

    async def generate(self, prompt):
        t = self.tracker
        t.setdefault("calls", {})[self.model_id] = t.get("calls", {}).get(self.model_id, 0) + 1
        t["active"][self.provider] = t["active"].get(self.provider, 0) + 1
        t["max"][self.provider] = max(t["max"].get(self.provider, 0), t["active"][self.provider])
        t["max_total"] = max(t.get("max_total", 0), sum(t["active"].values()))
        await asyncio.sleep(0.01)
        t["active"][self.provider] -= 1
        if self.fail:
            raise self.fail
        return ModelResponse(text="answer", latency_ms=5.0)


@pytest.fixture
def tracker():
    return {"active": {}, "max": {}}


@pytest.fixture
def rows(monkeypatch):
    stored = []
    monkeypatch.setattr(evaluator, "insert_result", lambda **kw: stored.append(kw))
    return stored


TASK = {"id": "t1", "prompt": "p", "reference_answer": "r", "scoring_method": "label_match"}


def test_provider_limit_is_respected(monkeypatch, tracker, rows):
    async def fake_score(**kw):
        return ScoredAnswer(5.0)

    monkeypatch.setattr(evaluator, "score_detailed", fake_score)
    sems_holder = {}

    async def go():
        sems_holder.update({p: asyncio.Semaphore(n) for p, n in {"openrouter": 1, "ollama": 2}.items()})
        models = [FakeModel("g", "openrouter", tracker), FakeModel("o", "ollama", tracker)]
        await asyncio.gather(*[
            evaluator._evaluate_single(m, TASK, 1, i, sems_holder) for m in models for i in range(6)
        ])

    asyncio.run(go())
    assert tracker["max"]["openrouter"] == 1
    assert tracker["max"]["ollama"] == 2
    assert len(rows) == 12
    # insert_result defaults status to "ok", so success rows carry no explicit status
    assert all(r.get("status", "ok") == "ok" for r in rows)


def test_providers_run_in_parallel_to_each_other(monkeypatch, tracker, rows):
    async def fake_score(**kw):
        return ScoredAnswer(5.0)

    monkeypatch.setattr(evaluator, "score_detailed", fake_score)

    async def go():
        sems = {"openrouter": asyncio.Semaphore(1), "ollama": asyncio.Semaphore(1)}
        models = [FakeModel("g", "openrouter", tracker), FakeModel("o", "ollama", tracker)]
        await asyncio.gather(*[evaluator._evaluate_single(m, TASK, 1, i, sems) for m in models for i in range(4)])

    asyncio.run(go())
    # Each provider is capped at 1, but both run at once: total concurrency reaches 2.
    assert tracker["max"] == {"openrouter": 1, "ollama": 1}
    assert tracker["max_total"] == 2


def test_model_failure_is_stored_as_error_row(monkeypatch, tracker, rows):
    async def fake_score(**kw):
        return ScoredAnswer(5.0)

    monkeypatch.setattr(evaluator, "score_detailed", fake_score)

    async def go():
        sems = {"openrouter": asyncio.Semaphore(1), "ollama": asyncio.Semaphore(1)}
        m = FakeModel("g", "openrouter", tracker, fail=ValueError("bad request"))
        await evaluator._evaluate_single(m, TASK, 1, 0, sems)

    asyncio.run(go())
    row = rows[0]
    assert row["status"] == "error"
    assert row["correctness_score"] is None and row["latency_ms"] is None
    assert "bad request" in row["error_message"]


def test_judge_failure_keeps_answer_and_marks_judge_error(monkeypatch, tracker, rows):
    async def fake_score(**kw):
        raise JudgeError("timeout")

    monkeypatch.setattr(evaluator, "score_detailed", fake_score)
    task = {**TASK, "scoring_method": "llm_judge"}

    async def go():
        sems = {"openrouter": asyncio.Semaphore(1), "ollama": asyncio.Semaphore(1)}
        await evaluator._evaluate_single(FakeModel("g", "openrouter", tracker), task, 1, 0, sems)

    asyncio.run(go())
    row = rows[0]
    assert row["status"] == "judge_error"
    assert row["model_answer"] == "answer"
    assert row["latency_ms"] == 5.0
    assert row["correctness_score"] is None


def test_judge_shares_the_ollama_limit_with_local_models(monkeypatch, tracker, rows):
    """A judge call must wait while a local model holds the only Ollama slot."""
    judge_started_while_busy = {"flag": False}

    async def fake_score(**kw):
        if tracker["active"].get("ollama"):
            judge_started_while_busy["flag"] = True
        return ScoredAnswer(4.0)

    monkeypatch.setattr(evaluator, "score_detailed", fake_score)
    task = {**TASK, "scoring_method": "llm_judge"}

    async def go():
        sems = {"openrouter": asyncio.Semaphore(1), "ollama": asyncio.Semaphore(1)}
        models = [FakeModel("g", "openrouter", tracker), FakeModel("o", "ollama", tracker)]
        await asyncio.gather(*[evaluator._evaluate_single(m, task, 1, i, sems) for m in models for i in range(4)])

    asyncio.run(go())
    assert not judge_started_while_busy["flag"]


def _fast_retry(monkeypatch):
    """Run the real with_retry but skip the backoff sleeps."""
    real = evaluator.with_retry

    async def no_sleep(_):
        return None

    async def fast(func, **kw):
        return await real(func, sleep=no_sleep, **kw)

    monkeypatch.setattr(evaluator, "with_retry", fast)


def _http_error(status):
    request = httpx.Request("POST", "http://test")
    return httpx.HTTPStatusError("boom", request=request, response=httpx.Response(status, request=request))


def test_ollama_gets_two_attempts_and_openrouter_four(monkeypatch, tracker, rows):
    _fast_retry(monkeypatch)

    async def go():
        sems = {"openrouter": asyncio.Semaphore(1), "ollama": asyncio.Semaphore(1)}
        o = FakeModel("o", "ollama", tracker, fail=httpx.ReadTimeout("slow"))
        g = FakeModel("g", "openrouter", tracker, fail=_http_error(503))
        await evaluator._evaluate_single(o, TASK, 1, 0, sems)
        await evaluator._evaluate_single(g, TASK, 1, 0, sems)

    asyncio.run(go())
    assert tracker["calls"] == {"o": 2, "g": 4}
    assert [r["status"] for r in rows] == ["error", "error"]


class WarmModel:
    def __init__(self, model_id, calls, provider="ollama", fail=None):
        self.model_id = model_id
        self.provider = provider
        self.calls = calls
        self.fail = fail

    async def warm_up(self):
        self.calls.append(self.model_id)
        if self.fail:
            raise self.fail


def _patch_judge_warm_up(monkeypatch, calls):
    async def fake_judge():
        calls.append("judge")

    monkeypatch.setattr(evaluator, "warm_up_judge", fake_judge)


def test_warm_up_loads_first_local_model_then_judge(monkeypatch):
    calls = []
    _patch_judge_warm_up(monkeypatch, calls)
    asyncio.run(evaluator._warm_up([WarmModel("a", calls), WarmModel("b", calls)], include_judge=True))
    assert calls == ["a", "judge"]  # "b" is skipped: loading it would evict "a" on 16 GB


def test_warm_up_ignores_cloud_models(monkeypatch):
    calls = []
    _patch_judge_warm_up(monkeypatch, calls)
    models = [WarmModel("g", calls, provider="openrouter"), WarmModel("o", calls)]
    asyncio.run(evaluator._warm_up(models, include_judge=False))
    assert calls == ["o"]


def test_warm_up_skips_judge_when_not_needed(monkeypatch):
    calls = []
    _patch_judge_warm_up(monkeypatch, calls)
    asyncio.run(evaluator._warm_up([WarmModel("a", calls)], include_judge=False))
    assert calls == ["a"]


def test_warm_up_failure_is_ignored_and_the_judge_still_loads(monkeypatch):
    calls = []
    _patch_judge_warm_up(monkeypatch, calls)
    models = [WarmModel("a", calls, fail=RuntimeError("ollama down"))]
    asyncio.run(evaluator._warm_up(models, include_judge=True))
    assert calls == ["a", "judge"]


def test_models_without_warm_up_do_nothing():
    from models import BaseModel

    class Plain(BaseModel):
        model_id = "p"
        provider = "openrouter"
        model_type = "cloud"

        async def generate(self, prompt):
            raise AssertionError("not used")

    asyncio.run(Plain().warm_up())  # must not raise


def _plan_tasks():
    tasks = []
    for cat in ("a", "b"):
        for i in range(3):
            method = "llm_judge" if i < 2 else "label_match"
            tasks.append({"id": f"{cat}{i}", "category": cat, "scoring_method": method})
    return tasks


def _coverage(monkeypatch, coverage, finished_runs=0):
    """Fake task coverage, so plan_run does not read the database."""
    monkeypatch.setattr(evaluator, "get_task_coverage", lambda dataset: coverage)
    monkeypatch.setattr(evaluator, "count_comparable_runs", lambda dataset: finished_runs)


def test_plan_run_counts_evaluations_and_judge_calls(monkeypatch, tracker):
    monkeypatch.setattr(evaluator, "load_tasks", lambda dataset: _plan_tasks())
    _coverage(monkeypatch, {"a2": 1, "b2": 1})  # the label_match tasks were already used
    models = [FakeModel("g", "openrouter", tracker), FakeModel("o", "ollama", tracker)]
    plan = evaluator.plan_run(models, repetitions=3, tasks_per_category=2, dataset="d")
    # 2 categories x 2 tasks (both llm_judge) = 4 tasks
    assert plan["tasks"] == 4
    assert plan["task_ids"] == ["a0", "a1", "b0", "b1"]
    assert plan["categories"] == ["a", "b"]
    assert plan["evaluations"] == 2 * 4 * 3
    assert plan["judge_calls"] == 2 * 4 * 3
    assert [m["provider"] for m in plan["models"]] == ["openrouter", "ollama"]


def test_plan_run_without_limit_uses_all_tasks(monkeypatch, tracker):
    monkeypatch.setattr(evaluator, "load_tasks", lambda dataset: _plan_tasks())
    plan = evaluator.plan_run([FakeModel("g", "openrouter", tracker)], repetitions=1, tasks_per_category=None, dataset="d")
    assert plan["tasks"] == 6
    assert plan["judge_calls"] == 4  # 2 of 3 tasks per category use the judge


def test_plan_run_lists_selected_tasks_sorted_by_category_and_id(monkeypatch, tracker):
    unsorted = [
        {"id": "z", "category": "b", "scoring_method": "label_match"},
        {"id": "y", "category": "a", "scoring_method": "label_match"},
        {"id": "x", "category": "b", "scoring_method": "llm_judge"},
    ]
    monkeypatch.setattr(evaluator, "load_tasks", lambda dataset: unsorted)
    _coverage(monkeypatch, {"x": 2})
    plan = evaluator.plan_run([FakeModel("g", "openrouter", tracker)], repetitions=1, tasks_per_category=1, dataset="d")
    assert plan["task_ids"] == ["y", "z"]  # "x" was used more often than "z"
    assert plan["judge_calls"] == 0


def test_tasks_removed_from_the_file_are_not_run_or_counted():
    file_tasks = [{"id": "a1", "category": "a", "scoring_method": "label_match"}]
    db_tasks = [
        {"id": "a1", "category": "a", "scoring_method": "label_match"},
        {"id": "old", "category": "a", "scoring_method": "llm_judge"},  # deleted from the dataset file
    ]
    selected = evaluator._select_run_tasks(file_tasks, db_tasks, None)
    assert [t["id"] for t in selected] == ["a1"]


# ---------------------------------------------------------------------------
# Traceability: judge details and task hash are stored with the result
# ---------------------------------------------------------------------------

def _run_one(tracker, task):
    async def go():
        sems = {"openrouter": asyncio.Semaphore(1), "ollama": asyncio.Semaphore(1)}
        await evaluator._evaluate_single(FakeModel("g", "openrouter", tracker), task, 1, 0, sems)

    asyncio.run(go())


def test_judge_details_are_stored_with_the_result(monkeypatch, tracker, rows):
    detail = JudgeResult(4.0, [], "Mostly right.", "judge-m", '{"raw": 1}', cost_usd=0.2)

    async def fake_score(**kw):
        return ScoredAnswer(4.0, detail)

    monkeypatch.setattr(evaluator, "score_detailed", fake_score)
    _run_one(tracker, {**TASK, "scoring_method": "llm_judge"})
    row = rows[0]
    assert row["correctness_score"] == 4.0
    assert row["judge_cost_usd"] == 0.2
    assert row["judge_reasoning"] == "Mostly right."
    assert row["judge_model"] == "judge-m"
    assert row["judge_raw"] == '{"raw": 1}'


def test_non_judge_result_has_no_judge_details(monkeypatch, tracker, rows):
    async def fake_score(**kw):
        return ScoredAnswer(5.0)

    monkeypatch.setattr(evaluator, "score_detailed", fake_score)
    _run_one(tracker, TASK)
    row = rows[0]
    assert row["judge_model"] is None and row["judge_raw"] is None and row["judge_cost_usd"] is None


def test_judge_error_stores_raw_output_and_judge_model(monkeypatch, tracker, rows):
    async def fake_score(**kw):
        raise JudgeError("bad json", raw="not json at all")

    monkeypatch.setattr(evaluator, "score_detailed", fake_score)
    _run_one(tracker, {**TASK, "scoring_method": "llm_judge"})
    row = rows[0]
    assert row["status"] == "judge_error"
    assert row["judge_raw"] == "not json at all"
    assert row["judge_model"] == evaluator.JUDGE_MODEL


def test_a_format_failure_stores_what_the_judge_read(monkeypatch, tracker, rows):
    read = Extraction("r", "e", "judge-m", '{"value": "r"}', cost_usd=0.1)

    async def fake_score(**kw):
        return ScoredAnswer(3.0, failure_type="extra_text", extraction=read)

    monkeypatch.setattr(evaluator, "score_detailed", fake_score)
    _run_one(tracker, TASK)  # label_match; the fake answer "answer" is a single wrong word
    row = rows[0]
    assert (row["judge_model"], row["judge_raw"], row["judge_cost_usd"]) == ("judge-m", '{"value": "r"}', 0.1)
    assert row["score_details"]["failure_type"] == "extra_text"


def test_usage_of_the_model_call_is_stored(monkeypatch, tracker, rows):
    async def generate(self, prompt):
        return ModelResponse(text="r", latency_ms=1.0, prompt_tokens=3, completion_tokens=2, cost_usd=0.01)

    monkeypatch.setattr(FakeModel, "generate", generate)
    _run_one(tracker, TASK)
    assert (rows[0]["prompt_tokens"], rows[0]["completion_tokens"], rows[0]["cost_usd"]) == (3, 2, 0.01)


def test_an_empty_answer_scores_zero_and_keeps_its_cost(tracker, rows):
    error = EmptyAnswerError("no text", {"cost_usd": 0.02, "prompt_tokens": 4, "completion_tokens": 0},
                             latency_ms=12.0, finish_reason="length")

    async def go():
        sems = {"openrouter": asyncio.Semaphore(1)}
        await evaluator._evaluate_single(FakeModel("g", "openrouter", tracker, fail=error), TASK, 1, 0, sems)

    asyncio.run(go())
    [row] = rows
    assert row.get("status", "ok") == "ok" and row["correctness_score"] == 0.0
    assert (row["model_answer"], row["latency_ms"], row["finish_reason"]) == ("", 12.0, "length")
    assert row["cost_usd"] == 0.02 and row["score_details"]["failure_type"] == "empty_answer"
    assert tracker["calls"]["g"] == 1  # not retried: with temperature 0 it would stay empty


def test_other_model_failures_stay_error_rows(tracker, rows):
    async def go():
        sems = {"openrouter": asyncio.Semaphore(1)}
        model = FakeModel("g", "openrouter", tracker, fail=RuntimeError("provider down"))
        await evaluator._evaluate_single(model, TASK, 1, 0, sems)

    asyncio.run(go())
    assert rows[0]["status"] == "error" and rows[0]["correctness_score"] is None


def test_every_result_stores_the_task_hash(monkeypatch, tracker, rows):
    async def fake_score(**kw):
        return ScoredAnswer(5.0)

    monkeypatch.setattr(evaluator, "score_detailed", fake_score)
    _run_one(tracker, TASK)
    assert rows[0]["task_hash"] == evaluator.task_hash(TASK)


# ---------------------------------------------------------------------------
# Datasets: one JSON file per dataset, ids unique across datasets
# ---------------------------------------------------------------------------

def _write_dataset(directory, name, tasks):
    import json
    (directory / f"{name}.json").write_text(json.dumps(tasks), encoding="utf-8")


def _task(task_id, category="c"):
    return {"id": task_id, "category": category, "prompt": "p", "reference_answer": "r", "scoring_method": "label_match"}


@pytest.fixture
def datasets_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluator, "DATASETS_DIR", tmp_path)
    return tmp_path


def test_datasets_are_loaded_by_file_name_and_tagged(datasets_dir):
    _write_dataset(datasets_dir, "alpha", [_task("a1")])
    _write_dataset(datasets_dir, "beta", [_task("b1"), _task("b2")])
    datasets = evaluator.load_datasets()
    assert list(datasets) == ["alpha", "beta"]
    assert [t["dataset"] for t in datasets["beta"]] == ["beta", "beta"]


def test_duplicate_task_id_across_datasets_is_rejected(datasets_dir):
    _write_dataset(datasets_dir, "alpha", [_task("x1")])
    _write_dataset(datasets_dir, "beta", [_task("x1")])
    with pytest.raises(ValueError, match="x1"):
        evaluator.load_datasets()


def test_task_with_missing_key_is_rejected(datasets_dir):
    broken = _task("a1")
    del broken["reference_answer"]
    _write_dataset(datasets_dir, "alpha", [broken])
    with pytest.raises(ValueError, match="reference_answer"):
        evaluator.load_datasets()


def test_task_with_unknown_scoring_method_is_rejected(datasets_dir):
    # A typo in a dataset must fail at load time, not halfway through a run.
    _write_dataset(datasets_dir, "alpha", [{**_task("a1"), "scoring_method": "exakt_match"}])
    with pytest.raises(ValueError, match="scoring_method"):
        evaluator.load_datasets()


def test_label_match_task_without_label_is_rejected(datasets_dir):
    # An empty label could never be matched: the task would always score 0.
    _write_dataset(datasets_dir, "alpha", [{**_task("a1"), "scoring_method": "label_match", "reference_answer": " "}])
    with pytest.raises(ValueError, match="no label"):
        evaluator.load_datasets()


def test_unknown_dataset_raises(datasets_dir):
    _write_dataset(datasets_dir, "alpha", [_task("a1")])
    with pytest.raises(evaluator.UnknownDatasetError):
        evaluator.load_tasks("nope")


def test_shipped_datasets_are_valid():
    """The real files in data/datasets load without duplicate ids or missing keys."""
    datasets = evaluator.load_datasets()
    assert "basic" in datasets
    assert all(datasets[name] for name in datasets)


def test_shipped_summaries_are_scored_by_the_judge():
    """Embedding similarity misses wrong numbers, names and negations: summaries go to the judge."""
    datasets = evaluator.load_datasets()
    summaries = [t for tasks in datasets.values() for t in tasks if t["category"] == "summarization"]
    assert summaries
    assert all(t["scoring_method"] == "llm_judge" for t in summaries)


def test_bank_classification_references_are_listed_queues():
    """A label_match intent task must name a queue that its own prompt offers."""
    tasks = [t for t in evaluator.load_datasets()["bank_support"] if t["category"] == "intent_classification"]
    assert tasks
    for task in tasks:
        assert task["scoring_method"] == "label_match"
        assert task["reference_answer"] in task["prompt"]


def test_an_unexpected_error_cancels_the_other_evaluations(monkeypatch, tracker):
    stored = []

    def insert(**kw):
        if kw["model_id"] == "broken":
            raise RuntimeError("database is locked")
        stored.append(kw)

    async def fake_score(**kw):
        return ScoredAnswer(5.0)

    monkeypatch.setattr(evaluator, "insert_result", insert)
    monkeypatch.setattr(evaluator, "score_detailed", fake_score)

    async def go():
        sems = {"openrouter": asyncio.Semaphore(1), "ollama": asyncio.Semaphore(1)}
        models = [FakeModel("broken", "openrouter", tracker), FakeModel("o", "ollama", tracker)]
        with pytest.raises(RuntimeError, match="database is locked"):
            await evaluator._evaluate_all(models, [TASK], 1, 5, sems)
        # No evaluation task is left that could call a model or store a result later.
        assert asyncio.all_tasks() == {asyncio.current_task()}

    asyncio.run(go())
    assert len(stored) < 5



def test_cloud_judge_without_key_fails_before_any_model_call(monkeypatch):
    monkeypatch.setattr(evaluator, "JUDGE_PROVIDER", "openrouter")
    monkeypatch.setattr(evaluator, "api_key", lambda: None)
    monkeypatch.setattr(evaluator, "init_db", lambda: None)
    monkeypatch.setattr(evaluator, "upsert_model", lambda *a, **k: None)
    monkeypatch.setattr(evaluator, "sync_tasks", lambda: None)
    monkeypatch.setattr(evaluator, "get_all_tasks", lambda: [])
    task = {"id": "t", "scoring_method": "llm_judge"}
    monkeypatch.setattr(evaluator, "load_tasks", lambda dataset: [task])
    monkeypatch.setattr(evaluator, "_select_run_tasks", lambda *a, **k: [task])

    def no_run(*a, **k):
        raise AssertionError("run must not be created")

    monkeypatch.setattr(evaluator, "create_run", no_run)
    with pytest.raises(EnvironmentError, match="OPENROUTER_API_KEY"):
        asyncio.run(evaluator.run_evaluation("basic", models=[FakeModel("m", "ollama", {})]))
