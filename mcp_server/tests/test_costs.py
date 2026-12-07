import pytest
from conftest import RUN_PLAN, result

from costs import estimate


def by_model(estimation):
    return {m["model_id"]: m for m in estimation["models"]}


def test_sums_the_average_cost_per_task_and_repetition():
    history = [result("openrouter-big", "t1", 0.002), result("openrouter-big", "t1", 0.004), result("openrouter-big", "t2", 0.010)]
    estimation = estimate({**RUN_PLAN, "repetitions": 2}, history)
    assert by_model(estimation)["openrouter-big"]["cost_usd"] == pytest.approx((0.003 + 0.010) * 2)
    assert by_model(estimation)["ollama-small"]["cost_usd"] == 0.0
    assert estimation["complete"]


def test_missing_task_falls_back_to_the_model_average():
    estimation = estimate(RUN_PLAN, [result("openrouter-big", "t1", 0.002)])
    big = by_model(estimation)["openrouter-big"]
    assert big["cost_usd"] == pytest.approx(0.004)
    assert "1 task(s) estimated" in big["basis"]


def test_changed_tasks_do_not_count():
    estimation = estimate(RUN_PLAN, [result("openrouter-big", "t1", 0.002), result("openrouter-big", "t2", 9.0, task_changed=True)])
    assert by_model(estimation)["openrouter-big"]["cost_usd"] == pytest.approx(0.004)


def test_model_without_history_is_unknown_not_free():
    estimation = estimate(RUN_PLAN, [result("ollama-small", "t1", None)])
    assert by_model(estimation)["openrouter-big"]["cost_usd"] is None
    assert estimation["unknown_models"] == ["openrouter-big"]
    assert not estimation["complete"] and "leaves out" in estimation["note"]


def test_judge_cost_covers_every_model_and_counts_missing_as_zero():
    history = [result("openrouter-big", "t1", 0.001, judge=0.02), result("openrouter-big", "t2", 0.001, judge=None)]
    estimation = estimate(RUN_PLAN, history)
    # (0.02 + 0.0) per answer for both tasks, times 2 models
    assert estimation["judge"]["cost_usd"] == pytest.approx(0.04)
    assert estimation["total_usd"] == pytest.approx(0.002 + 0.04)


def test_no_judge_calls_planned():
    estimation = estimate({**RUN_PLAN, "judge_calls": 0}, [result("openrouter-big", "t1", 0.001, judge=0.5)])
    assert estimation["judge"]["cost_usd"] is None
    assert estimation["complete"]
