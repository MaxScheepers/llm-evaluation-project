from conftest import RUN_1, result

import shaping


def test_cut_marks_what_is_missing():
    assert shaping.cut("abc", 5) == "abc"
    assert shaping.cut(None, 5) is None
    assert shaping.cut("abcdefgh", 3) == "abc… [5 more characters]"


def test_compact_task_keeps_a_preview_only():
    task = {"id": "t1", "dataset": "d", "category": "c", "scoring_method": "llm_judge", "prompt": "x" * 500,
            "reference_answer": "secret", "must": ["m"], "n_valid": 3, "avg_score": 4.2}
    shaped = shaping.compact_task(task)
    assert "reference_answer" not in shaped and "must" not in shaped
    assert shaped["prompt_preview"].startswith("x" * 200) and "300 more" in shaped["prompt_preview"]


def test_run_page_filters_and_pages():
    page = shaping.run_page(RUN_1, model_id="openrouter-big", task_id=None, status=None, limit=1, offset=0, details=False)
    assert page["n_results"] == 4 and page["n_matching"] == 2
    assert [r["task_id"] for r in page["results"]] == ["t1"]
    assert page["next_offset"] == 1
    last = shaping.run_page(RUN_1, model_id="openrouter-big", task_id=None, status=None, limit=1, offset=1, details=False)
    assert last["next_offset"] is None


def test_run_page_leaves_out_heavy_fields_unless_asked():
    compact = shaping.run_page(RUN_1, model_id=None, task_id="t1", status=None, limit=10, offset=0, details=False)
    full = shaping.run_page(RUN_1, model_id=None, task_id="t1", status=None, limit=10, offset=0, details=True)
    assert "judge_raw" not in compact["results"][0] and "prompt" not in compact["results"][0]
    assert len(compact["results"][0]["model_answer"]) < 600
    assert full["results"][0]["judge_raw"] == "{}" and len(full["results"][0]["model_answer"]) == 600


def test_summary_per_model():
    summary = {row["model_id"]: row for row in shaping.summarize_by(RUN_1["results"], "model_id")}
    assert summary["openrouter-big"]["cost_usd"] == 0.006
    assert summary["ollama-small"]["cost_usd"] is None
    assert summary["ollama-small"]["avg_quality_score"] == 4.0


def test_model_detail_has_one_line_per_task():
    detail = {"model_id": "m", "category_scores": [{"category": "faq", "avg_score": 4.0}],
              "task_results": [result("m", "t1", 0.1), result("m", "t1", 0.1, status="error"), result("m", "t2", 0.1)]}
    shaped = shaping.model_detail(detail)
    assert shaped["n_results"] == 3
    assert [(t["task_id"], t["n_results"], t["n_not_ok"], t["category"]) for t in shaped["tasks"]] == [
        ("t1", 2, 1, "faq"), ("t2", 1, 0, "faq")]
