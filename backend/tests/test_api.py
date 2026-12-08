"""API route tests with a temporary database and temporary datasets (no network, no models)."""

import json

import pytest
from fastapi.testclient import TestClient

import database as db
import evaluator
import main

MODEL = "openrouter-qwen/qwen3.8-27b"  # model ids can contain a slash


def _task(task_id, category="factual", dataset_method="label_match"):
    return {"id": task_id, "category": category, "prompt": f"prompt {task_id}",
            "reference_answer": "r", "scoring_method": dataset_method}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "eval.db")
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    (datasets / "basic.json").write_text(json.dumps([_task("t1"), _task("t2", "code")]), encoding="utf-8")
    (datasets / "hard.json").write_text(json.dumps([_task("h1")]), encoding="utf-8")
    monkeypatch.setattr(evaluator, "DATASETS_DIR", datasets)

    db.init_db()
    evaluator.sync_tasks()
    db.upsert_model(MODEL, MODEL, "openrouter", "cloud")
    for dataset, task_id, score in [("basic", "t1", 4.0), ("hard", "h1", 2.0)]:
        run_id = db.create_run(dataset=dataset)
        db.finish_run(run_id, "completed")
        db.insert_result(run_id, MODEL, task_id, 0, "ans", score, 100.0)
    return TestClient(main.app)


def test_model_detail_works_for_an_id_with_an_encoded_slash(client):
    # The browser sends encodeURIComponent(id): the slash arrives as %2F.
    resp = client.get("/results/openrouter-qwen%2Fqwen3.8-27b?scope=all")
    assert resp.status_code == 200
    assert resp.json()["model_id"] == MODEL


def test_model_detail_works_for_an_id_with_a_plain_slash(client):
    assert client.get("/results/openrouter-qwen/qwen3.8-27b?scope=last").status_code == 200


def test_model_detail_unknown_model_is_404(client):
    assert client.get("/results/nope%2Fnope?scope=all").status_code == 404


def test_datasets_list_names_counts_and_categories(client):
    by_name = {d["name"]: d for d in client.get("/datasets").json()}
    assert by_name["basic"]["n_tasks"] == 2
    assert by_name["basic"]["categories"] == {"factual": 1, "code": 1}
    assert by_name["hard"]["n_tasks"] == 1


def test_tasks_can_be_filtered_by_dataset_and_carry_stats(client):
    tasks = client.get("/tasks?dataset=basic").json()
    assert [t["id"] for t in tasks] == ["t2", "t1"]  # sorted by category, then id
    t1 = next(t for t in tasks if t["id"] == "t1")
    assert t1["avg_score"] == 4.0 and t1["n_valid"] == 1 and t1["dataset"] == "basic"
    assert next(t for t in tasks if t["id"] == "t2")["avg_score"] is None


def test_tasks_without_dataset_lists_all_datasets(client):
    assert {t["id"] for t in client.get("/tasks").json()} == {"t1", "t2", "h1"}


def test_unknown_dataset_is_404(client):
    assert client.get("/tasks?dataset=nope").status_code == 404
    assert client.get("/results?dataset=nope").status_code == 404


def test_leaderboard_of_one_dataset(client):
    rows = client.get("/results?dataset=hard&scope=all").json()
    assert rows[0]["quality_score"] == 2.0


def test_leaderboard_without_dataset_is_the_allrounder(client):
    rows = client.get("/results?scope=all").json()
    assert rows[0]["quality_score"] == pytest.approx(3.0)  # (4.0 + 2.0) / 2
    assert rows[0]["n_datasets"] == 2


def test_leaderboard_last_without_dataset_is_only_the_newest_run(client):
    rows = client.get("/results?scope=last").json()
    assert rows[0]["quality_score"] == 2.0  # the "hard" run is the newest
    assert "n_datasets" not in rows[0]


def test_leaderboard_for_a_single_run(client):
    assert client.get("/results?dataset=basic&run=1").json()[0]["quality_score"] == 4.0


def test_a_run_without_dataset_is_rejected(client):
    assert client.get("/results?run=1").status_code == 422


def test_run_endpoint_returns_metadata_and_all_results(client):
    body = client.get("/runs/1").json()
    assert body["run"]["dataset"] == "basic"
    assert [r["model_answer"] for r in body["results"]] == ["ans"]
    assert client.get("/runs/999").status_code == 404


def test_runs_list_contains_the_dataset(client):
    assert {r["dataset"] for r in client.get("/runs").json()} == {"basic", "hard"}


def test_starting_a_run_requires_a_dataset(client):
    assert client.post("/run", json={"repetitions": 1}).status_code == 422
    assert client.post("/run", json={"dataset": "nope"}).status_code == 404


def test_run_plan_requires_a_known_dataset(client):
    assert client.get("/run/plan").status_code == 422
    assert client.get("/run/plan?dataset=nope").status_code == 404


def test_excluded_results_route(client):
    assert client.get("/excluded-results?scope=all").json() == {"task_changed": 0, "judge_changed": 0}
    db.upsert_tasks([_task("t2", "code")], retire_others=True)  # t1 and h1 are gone
    assert client.get("/excluded-results?scope=all").json() == {"task_changed": 2, "judge_changed": 0}
    assert client.get("/excluded-results?dataset=basic").json() == {"task_changed": 1, "judge_changed": 0}
    assert client.get("/excluded-results?dataset=nope").status_code == 404


def test_a_run_shows_its_generation_config_with_types_kept(client):
    run_id = db.create_run(dataset="basic", generation_config={"temperature": 0.0, "seed": 42, "reasoning": False})
    config = client.get(f"/runs/{run_id}").json()["run"]["generation_config"]
    assert config == {"temperature": 0.0, "seed": 42, "reasoning": False}
    assert config["reasoning"] is False and type(config["seed"]) is int


def test_run_results_can_be_filtered_and_paged(client):
    run_id = db.create_run(dataset="basic")
    for index in range(3):
        db.insert_result(run_id, MODEL, "t1", index, f"a{index}", 3.0, 10.0)
    db.insert_result(run_id, MODEL, "t2", 0, "b", 1.0, 10.0, status="error")
    page = client.get(f"/runs/{run_id}/results?task_id=t1&limit=2").json()
    assert page["n_matching"] == 3
    assert [r["model_answer"] for r in page["results"]] == ["a0", "a1"]
    rest = client.get(f"/runs/{run_id}/results?task_id=t1&limit=2&offset=2").json()
    assert [r["model_answer"] for r in rest["results"]] == ["a2"]
    errors = client.get(f"/runs/{run_id}/results?status=error").json()
    assert errors["n_matching"] == 1 and errors["results"][0]["task_id"] == "t2"
    assert client.get("/runs/999/results").status_code == 404
    assert client.get(f"/runs/{run_id}/results?limit=500").status_code == 422


def test_costs_average_only_comparable_runs_with_todays_settings(client):
    current = main.GENERATION_CONFIG
    good = db.create_run(dataset="basic", generation_config=current)
    db.finish_run(good, "completed")
    db.insert_result(good, MODEL, "t1", 0, "a", 4.0, 10.0, cost_usd=0.002, judge_cost_usd=0.01)
    db.insert_result(good, MODEL, "t1", 1, "a", 4.0, 10.0, cost_usd=0.004, judge_cost_usd=None)
    other_settings = db.create_run(dataset="basic", generation_config={**current, "reasoning": True})
    db.finish_run(other_settings, "completed")
    db.insert_result(other_settings, MODEL, "t1", 0, "a", 4.0, 10.0, cost_usd=9.0)
    cancelled = db.create_run(dataset="basic", generation_config=current)
    db.finish_run(cancelled, "failed")
    db.insert_result(cancelled, MODEL, "t1", 0, "a", 4.0, 10.0, cost_usd=9.0)

    rows = client.get("/costs?dataset=basic").json()
    assert rows == [{"model_id": MODEL, "task_id": "t1", "n": 2, "n_cost": 2,
                     "avg_cost_usd": pytest.approx(0.003), "avg_judge_cost_usd": pytest.approx(0.005)}]
    assert client.get("/costs?dataset=nope").status_code == 404
