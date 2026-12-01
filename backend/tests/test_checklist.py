"""The judge checklist: dataset validation, storage, task hash and the schema upgrade."""

import json
import sqlite3
from contextlib import closing

import pytest

import database as db
import evaluator

TASK = {"id": "j1", "category": "summarization", "prompt": "p", "reference_answer": "r",
        "scoring_method": "llm_judge", "must": ["a"], "must_not": ["b"]}


def _load(tmp_path, monkeypatch, task):
    (tmp_path / "basic.json").write_text(json.dumps([task]), encoding="utf-8")
    monkeypatch.setattr(evaluator, "DATASETS_DIR", tmp_path)
    return evaluator.load_datasets()["basic"]


@pytest.mark.parametrize("change", [
    {"must": None}, {"must": []}, {"must": "a"}, {"must": [""]}, {"must_not": "b"}, {"must_not": [1]},
])
def test_a_judged_task_with_a_broken_checklist_is_rejected(tmp_path, monkeypatch, change):
    with pytest.raises(ValueError, match="checklist"):
        _load(tmp_path, monkeypatch, {**TASK, **change})


@pytest.mark.parametrize("must_not", [[], ["b"]])
def test_must_not_may_be_empty(tmp_path, monkeypatch, must_not):
    assert _load(tmp_path, monkeypatch, {**TASK, "must_not": must_not})


def test_every_shipped_dataset_loads():
    assert set(evaluator.load_datasets()) >= {"basic", "bank_support"}


def test_the_checklist_is_stored_and_hashes_like_the_file_task(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "eval.db")
    db.init_db()
    db.upsert_tasks([TASK])
    stored = db.get_all_tasks()[0]
    assert stored["rubric"] == {"must": ["a"], "must_not": ["b"]}
    assert db.task_hash(stored) == db.task_hash(TASK)


def test_a_changed_checklist_changes_the_task_hash():
    assert db.task_hash(TASK) != db.task_hash({**TASK, "must": ["other"]})


def test_init_db_adds_the_rubric_column_to_an_existing_database(tmp_path, monkeypatch):
    path = tmp_path / "eval.db"
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE tasks (id TEXT PRIMARY KEY, category TEXT, prompt TEXT, "
                     "reference_answer TEXT, scoring_method TEXT, dataset TEXT, tests TEXT)")
    monkeypatch.setattr(db, "DB_PATH", path)
    db.init_db()
    db.init_db()  # a second start must not try to add it again
    db.upsert_tasks([TASK])
    assert db.get_all_tasks()[0]["rubric"]["must"] == ["a"]
