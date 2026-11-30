"""
Tests for stats.py: Wilson interval, bootstrap intervals, stratified resampling and
paired ranks. Pure numpy, no database.
"""

import numpy as np
import pytest

import stats


def _idx(categories, n_boot=stats.N_BOOT, seed=stats.SEED):
    return stats.resample_indices(categories, n_boot, np.random.default_rng(seed))


def _cats(n_per_cat=5, n_cats=4):
    return [f"c{c}" for c in range(n_cats) for _ in range(n_per_cat)]


# ---------------------------------------------------------------------------
# Wilson interval
# ---------------------------------------------------------------------------

def test_wilson_all_correct_known_value():
    low, high = stats.wilson_interval(8, 8)
    assert low == pytest.approx(0.676, abs=1e-3)
    assert high == pytest.approx(1.0)


def test_wilson_half_known_value():
    low, high = stats.wilson_interval(5, 10)
    assert low == pytest.approx(0.2366, abs=1e-3)
    assert high == pytest.approx(0.7634, abs=1e-3)


def test_wilson_used_for_pass_fail_scores_scaled_to_five():
    scores = np.array([5.0] * 12)
    result = stats.model_interval(scores, _idx(["c"] * 12))
    low, _ = stats.wilson_interval(12, 12)
    assert result["ci_low"] == pytest.approx(low * 5)
    assert result["ci_high"] == pytest.approx(5.0)
    # Wilson is only the shown range: the bootstrap means still go to the allrounder.
    assert result["samples"] is not None and np.all(result["samples"] == 5.0)


# ---------------------------------------------------------------------------
# Bootstrap interval
# ---------------------------------------------------------------------------

def test_percentile_ci_contains_the_mean():
    rng = np.random.default_rng(1)
    scores = rng.uniform(0, 5, 20)
    result = stats.model_interval(scores, _idx(_cats()))
    assert result["ci_low"] < scores.mean() < result["ci_high"]


def test_percentile_ci_narrows_with_more_tasks():
    rng = np.random.default_rng(1)
    widths = []
    for n_per_cat in (3, 12):
        scores = rng.uniform(0, 5, 4 * n_per_cat)
        r = stats.model_interval(scores, _idx(_cats(n_per_cat)))
        widths.append(r["ci_high"] - r["ci_low"])
    assert widths[1] < widths[0]


def test_no_interval_below_ten_tasks_and_rough_below_twenty():
    scores = np.linspace(0, 5, 9)
    assert stats.model_interval(scores, _idx(["c"] * 9))["ci_low"] is None
    r = stats.model_interval(np.linspace(0, 5, 12), _idx(["c"] * 12))
    assert r["ci_low"] is not None and r["ci_rough"] and r["n_tasks"] == 12
    r = stats.model_interval(np.linspace(0, 5, 20), _idx(["c"] * 20))
    assert not r["ci_rough"]


def test_missing_tasks_are_skipped():
    scores = np.array([np.nan] * 5 + [4.0, 3.0] * 5)
    r = stats.model_interval(scores, _idx(["c"] * 15))
    assert r["n_tasks"] == 10
    assert 3.0 <= r["ci_low"] <= r["ci_high"] <= 4.0


# ---------------------------------------------------------------------------
# Stratified resampling
# ---------------------------------------------------------------------------

def test_stratified_resampling_keeps_category_counts():
    cats = np.array(["b", "a", "b", "a", "c", "c", "a"])
    idx = _idx(cats, n_boot=200)
    for c in "abc":
        assert np.all((cats[idx] == c).sum(axis=1) == (cats == c).sum())


def test_category_with_one_task_falls_back_to_unstratified():
    cats = np.array(["a", "a", "a", "b"])
    idx = _idx(cats, n_boot=500)
    counts = (cats[idx] == "b").sum(axis=1)
    assert len(set(counts.tolist())) > 1


# ---------------------------------------------------------------------------
# Paired ranks
# ---------------------------------------------------------------------------

def _board(matrix, eligible=None):
    m = np.asarray(matrix, dtype=float)
    return stats.analyse_board(m, _cats(m.shape[1] // 4), eligible or [True] * len(m))


def test_clearly_better_model_ranks_above():
    rng = np.random.default_rng(3)
    base = rng.uniform(1, 3, 20)
    out = _board([base, base + 1.5])
    assert [o["rank"] for o in out] == [2, 1]


def test_identical_models_tie():
    rng = np.random.default_rng(3)
    base = rng.uniform(0, 5, 20)
    out = _board([base, base.copy(), base + 2])
    assert [o["rank"] for o in out] == [2, 2, 1]


def test_fewer_than_ten_shared_tasks_is_a_tie():
    a = np.array([0.0] * 8 + [np.nan] * 12)
    b = np.array([5.0] * 8 + [np.nan] * 12)
    out = _board([a, b])
    assert [o["rank"] for o in out] == [1, 1]


def test_ineligible_models_get_no_rank_and_push_nobody_down():
    rng = np.random.default_rng(3)
    base = rng.uniform(1, 3, 20)
    out = _board([base, base + 1.5], eligible=[True, False])
    assert [o["rank"] for o in out] == [1, None]


def test_results_are_deterministic_with_the_seed():
    rng = np.random.default_rng(5)
    matrix = rng.uniform(0, 5, (3, 20))
    first, second = _board(matrix), _board(matrix)
    for a, b in zip(first, second):
        assert (a["ci_low"], a["ci_high"], a["rank"]) == (b["ci_low"], b["ci_high"], b["rank"])


def test_allrounder_averages_paired_samples():
    low = np.full(stats.N_BOOT, 2.0) + np.linspace(-0.1, 0.1, stats.N_BOOT)
    high = low + 1.0
    out = stats.analyse_allrounder([low, high, None], [True, True, True])
    assert [o["rank"] for o in out] == [2, 1, None]
    assert out[0]["ci_low"] < 2.0 < out[0]["ci_high"]
    assert out[2]["ci_low"] is None


def test_wilson_case_model_gets_a_rank():
    rng = np.random.default_rng(3)
    perfect = np.full(20, 5.0)
    weaker = rng.uniform(1, 3, 20)
    out = _board([weaker, perfect])
    assert [o["rank"] for o in out] == [2, 1]
    assert out[1]["samples"] is not None


# ---------------------------------------------------------------------------
# Pairing and shared tasks
# ---------------------------------------------------------------------------

def test_pairing_detects_a_small_constant_lead_despite_overlapping_ranges():
    rng = np.random.default_rng(11)
    base = rng.uniform(0, 4.8, 20)  # large variance between tasks
    out = _board([base, base + 0.2])
    a, b = out
    assert a["ci_high"] > b["ci_low"]  # the ranges overlap ...
    assert [a["rank"], b["rank"]] == [2, 1]  # ... but the paired difference is clear


def test_models_are_compared_only_on_shared_tasks():
    rng = np.random.default_rng(13)
    shared = rng.uniform(0, 5, 20)
    a = np.concatenate([shared, np.full(8, 5.0), np.full(8, np.nan)])
    b = np.concatenate([shared, np.full(8, np.nan), np.full(8, 0.0)])
    out = _board([a, b])
    assert out[0]["ci_low"] > out[1]["ci_low"]  # a looks better overall ...
    assert [o["rank"] for o in out] == [1, 1]  # ... but on shared tasks they are equal


# ---------------------------------------------------------------------------
# Seeds per board
# ---------------------------------------------------------------------------

def test_boards_with_the_same_structure_get_different_index_sets():
    cats = _cats()
    first = stats.resample_indices(cats, 100, np.random.default_rng(stats.board_seed("basic")))
    second = stats.resample_indices(cats, 100, np.random.default_rng(stats.board_seed("hard")))
    again = stats.resample_indices(cats, 100, np.random.default_rng(stats.board_seed("basic")))
    assert not np.array_equal(first, second)
    assert np.array_equal(first, again)
    assert stats.board_seed(None) != stats.board_seed("basic")
