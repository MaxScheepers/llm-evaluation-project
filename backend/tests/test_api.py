"""API route tests with a temporary database (no network, no models)."""

import pytest
from fastapi.testclient import TestClient

import database as db
import main


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "eval.db")
    db.init_db()
    db.upsert_tasks([{"id": "t1", "category": "factual", "prompt": "p",
                      "reference_answer": "r", "scoring_method": "exact_match"}])
    # Model ids can contain a slash, e.g. Groq's "qwen/qwen3.8-27b".
    db.upsert_model("groq-qwen/qwen3.8-27b", "groq-qwen/qwen3.8-27b", "groq", "cloud")
    run_id = db.create_run()
    db.finish_run(run_id, "completed")
    db.insert_result(run_id, "groq-qwen/qwen3.8-27b", "t1", 0, "ans", 5.0, 100.0)
    return TestClient(main.app)


def test_model_detail_works_for_an_id_with_an_encoded_slash(client):
    # The browser sends encodeURIComponent(id): the slash arrives as %2F.
    resp = client.get("/results/groq-qwen%2Fqwen3.8-27b?scope=all")
    assert resp.status_code == 200
    assert resp.json()["model_id"] == "groq-qwen/qwen3.8-27b"


def test_model_detail_works_for_an_id_with_a_plain_slash(client):
    assert client.get("/results/groq-qwen/qwen3.8-27b?scope=last").status_code == 200


def test_model_detail_unknown_model_is_404(client):
    assert client.get("/results/nope%2Fnope?scope=all").status_code == 404
