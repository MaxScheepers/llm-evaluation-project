import pytest
from conftest import RUN_PLAN, cost

from costs import estimate


def by_model(estimation):
    return {m["model_id"]: m for m in estimation["models"]}


def test_sums_the_average_cost_per_task_and_repetition():
    history = [cost("openrouter-big", "t1", 0.003), cost("openrouter-big", "t2", 0.010)]
    estimation = estimate({**RUN_PLAN, "repetitions": 2}, history)
    assert by_model(estimation)["openrouter-big"]["cost_usd"] == pytest.approx((0.003 + 0.010) * 2)
    assert by_model(estimation)["ollama-small"]["cost_usd"] == 0.0
    assert estimation["complete"]


def test_missing_task_falls_back_to_the_weighted_model_average():
    history = [cost("openrouter-big", "t1", 0.002, n=3), cost("openrouter-big", "t3", 0.006, n=1)]
    big = by_model(estimate(RUN_PLAN, history))["openrouter-big"]
    # t1 known; t2 unknown: (0.002 * 3 + 0.006) / 4 = 0.003
    assert big["cost_usd"] == pytest.approx(0.002 + 0.003)
    assert "1 task(s) estimated" in big["basis"]


def test_model_without_history_is_unknown_not_free():
    estimation = estimate(RUN_PLAN, [cost("ollama-small", "t1", None)])
    assert by_model(estimation)["openrouter-big"]["cost_usd"] is None
    assert estimation["unknown_models"] == ["openrouter-big"]
    assert not estimation["complete"] and "leaves out" in estimation["note"]


def test_judge_cost_is_weighted_over_models_and_covers_every_model():
    history = [cost("ollama-small", "t1", None, judge=0.03, n=1), cost("openrouter-big", "t1", 0.001, judge=0.01, n=3),
               cost("openrouter-big", "t2", 0.001, judge=0.0, n=1)]
    estimation = estimate(RUN_PLAN, history)
    # t1: (0.03 + 0.01 * 3) / 4 = 0.015; t2: 0.0; per answer 0.015, times 2 models
    assert estimation["judge"]["cost_usd"] == pytest.approx(0.03)
    assert estimation["total_usd"] == pytest.approx(0.002 + 0.03)


def test_no_judge_calls_planned():
    estimation = estimate({**RUN_PLAN, "judge_calls": 0}, [cost("openrouter-big", "t1", 0.001, judge=0.5)])
    assert estimation["judge"]["cost_usd"] is None
    assert estimation["complete"]
