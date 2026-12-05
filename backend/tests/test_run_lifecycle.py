"""
Startup and the routes that control a run: start, cancel, reset.

The evaluation itself is replaced by a fake that creates a run and then waits, so the
tests decide when it ends. TestClient is used as a context manager: that runs the
lifespan, and all requests share one event loop, which keeps the background task alive
between requests.
"""

import asyncio
import json
import logging
import threading
import time

import pytest
from fastapi.testclient import TestClient

import database as db
import evaluator
import main
from models import OllamaModel

TIMEOUT_S = 5.0


def _wait_until(condition) -> None:
    deadline = time.monotonic() + TIMEOUT_S
    while not condition():
        if time.monotonic() > deadline:
            pytest.fail("condition not reached in time")
        time.sleep(0.005)


def _run_is_over() -> bool:
    return main._active_task is None


class FakeEvaluation:
    """Stands in for evaluator.run_evaluation."""

    def __init__(self):
        self.calls = []
        self.started = threading.Event()
        self.release = threading.Event()
        self.error: Exception | None = None

    async def __call__(self, **kwargs):
        self.calls.append(kwargs)
        run_id = db.create_run(dataset=kwargs["dataset"])
        self.started.set()
        while not self.release.is_set():
            await asyncio.sleep(0.005)
        if self.error:
            raise self.error
        db.finish_run(run_id, "completed")
        return run_id


@pytest.fixture
def datasets(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "eval.db")
    folder = tmp_path / "datasets"
    folder.mkdir()
    task = {"id": "t1", "category": "factual", "prompt": "p", "reference_answer": "r", "scoring_method": "llm_judge",
            "must": ["m"]}
    (folder / "basic.json").write_text(json.dumps([task]), encoding="utf-8")
    monkeypatch.setattr(evaluator, "DATASETS_DIR", folder)
    return folder


@pytest.fixture
def evaluation(monkeypatch):
    fake = FakeEvaluation()
    monkeypatch.setattr(main, "run_evaluation", fake)
    monkeypatch.setattr(main, "build_default_models", lambda: [OllamaModel("m:1b")])
    monkeypatch.setattr(main, "_active_task", None)
    yield fake
    fake.release.set()


@pytest.fixture
def client(datasets, evaluation):
    with TestClient(main.app) as c:
        yield c


def _start(client, evaluation, **config):
    resp = client.post("/run", json={"dataset": "basic", **config})
    assert resp.status_code == 202
    assert evaluation.started.wait(TIMEOUT_S)
    return resp


def _statuses(client):
    return [r["status"] for r in client.get("/runs").json()]


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------

def test_startup_creates_the_database_and_loads_the_tasks(client):
    assert [t["id"] for t in db.get_all_tasks()] == ["t1"]
    assert client.get("/health").json() == {"status": "ok"}


def test_startup_marks_runs_of_a_previous_session_as_failed(datasets, evaluation):
    db.init_db()
    stale = db.create_run(dataset="basic")
    with TestClient(main.app):
        assert db.get_run(stale)["status"] == "failed"


def test_a_broken_dataset_file_stops_the_start(datasets, evaluation):
    (datasets / "broken.json").write_text('[{"id": "x"}]', encoding="utf-8")
    with pytest.raises(ValueError, match="broken"):
        with TestClient(main.app):
            pass


# ---------------------------------------------------------------------------
# Start
# ---------------------------------------------------------------------------

def test_a_run_gets_the_requested_settings_and_completes(client, evaluation):
    _start(client, evaluation, repetitions=2, tasks_per_category=4)
    assert _statuses(client) == ["running"]
    evaluation.release.set()
    _wait_until(_run_is_over)
    assert _statuses(client) == ["completed"]
    call = evaluation.calls[0]
    assert (call["dataset"], call["repetitions"], call["tasks_per_category"]) == ("basic", 2, 4)


def test_a_second_run_is_rejected_while_one_is_running(client, evaluation):
    _start(client, evaluation)
    resp = client.post("/run", json={"dataset": "basic"})
    assert resp.status_code == 409
    assert "already in progress" in resp.json()["detail"]
    assert len(evaluation.calls) == 1


def test_a_new_run_can_start_after_the_previous_one_ended(client, evaluation):
    _start(client, evaluation)
    evaluation.release.set()
    _wait_until(_run_is_over)
    assert client.post("/run", json={"dataset": "basic"}).status_code == 202
    _wait_until(lambda: len(evaluation.calls) == 2 and _run_is_over())


@pytest.mark.parametrize("settings", [{"repetitions": 0}, {"repetitions": 6}, {"tasks_per_category": 11}])
def test_settings_outside_the_limits_are_rejected(client, evaluation, settings):
    assert client.post("/run", json={"dataset": "basic", **settings}).status_code == 422
    assert evaluation.calls == []


def test_a_crashing_evaluation_is_logged_and_does_not_block_the_next(client, evaluation, caplog):
    evaluation.error = RuntimeError("boom")
    with caplog.at_level(logging.ERROR, logger="api"):
        _start(client, evaluation)
        evaluation.release.set()
        _wait_until(_run_is_over)
    record = next(r for r in caplog.records if r.getMessage() == "Background evaluation failed")
    assert record.exc_info[1] is evaluation.error
    assert client.post("/run", json={"dataset": "basic"}).status_code == 202


# ---------------------------------------------------------------------------
# Cancel
# ---------------------------------------------------------------------------

def test_cancel_stops_the_run_and_marks_it_failed(client, evaluation):
    _start(client, evaluation)
    resp = client.post("/run/cancel")
    assert resp.status_code == 200 and resp.json()["status"] == "cancelled"
    _wait_until(_run_is_over)
    assert _statuses(client) == ["failed"]


def test_cancel_without_a_run_is_409(client):
    assert client.post("/run/cancel").status_code == 409


# ---------------------------------------------------------------------------
# Reset
# ---------------------------------------------------------------------------

def test_reset_deletes_runs_and_results(client):
    db.upsert_model("m", "m", "ollama", "local")
    run_id = db.create_run(dataset="basic")
    db.insert_result(run_id, "m", "t1", 0, "a", 5.0, 1.0)
    db.finish_run(run_id, "completed")

    assert client.delete("/results").status_code == 200
    assert client.get("/runs").json() == []
    assert client.get("/results?scope=all").json() == []
    assert [t["id"] for t in db.get_all_tasks()] == ["t1"]  # tasks stay


def test_reset_is_rejected_while_a_run_is_running(client, evaluation):
    _start(client, evaluation)
    assert client.delete("/results").status_code == 409
    assert _statuses(client) == ["running"]


# ---------------------------------------------------------------------------
# What a run would do
# ---------------------------------------------------------------------------

def test_run_plan_describes_the_run(client):
    plan = client.get("/run/plan?dataset=basic&repetitions=2").json()
    assert plan["task_ids"] == ["t1"]
    assert plan["models"] == [{"model_id": "ollama-m-1b", "provider": "ollama", "type": "local"}]
    assert (plan["evaluations"], plan["judge_calls"]) == (2, 2)


def test_models_lists_the_registered_models(client):
    db.upsert_model("m", "m", "openrouter", "cloud")
    assert [(m["id"], m["type"]) for m in client.get("/models").json()] == [("m", "cloud")]
