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
    result = stats.model_interval(scores, _idx(["c"] * 12), ["c"] * 12)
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
    result = stats.model_interval(scores, _idx(_cats()), _cats())
    assert result["ci_low"] < scores.mean() < result["ci_high"]


def test_percentile_ci_narrows_with_more_tasks():
    rng = np.random.default_rng(1)
    widths = []
    for n_per_cat in (3, 12):
        scores = rng.uniform(0, 5, 4 * n_per_cat)
        r = stats.model_interval(scores, _idx(_cats(n_per_cat)), _cats(n_per_cat))
        widths.append(r["ci_high"] - r["ci_low"])
    assert widths[1] < widths[0]


def test_no_interval_below_ten_tasks():
    scores = np.linspace(0, 5, 9)
    assert stats.model_interval(scores, _idx(["c"] * 9), ["c"] * 9)["ci_low"] is None
    r = stats.model_interval(np.linspace(0, 5, 12), _idx(["c"] * 12), ["c"] * 12)
    assert r["ci_low"] is not None and r["n_scored"] == 12


def test_missing_tasks_are_skipped():
    scores = np.array([np.nan] * 5 + [4.0, 3.0] * 5)
    r = stats.model_interval(scores, _idx(["c"] * 15), ["c"] * 15)
    assert r["n_scored"] == 10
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


def test_allrounder_ranks_by_paired_tasks_of_all_datasets():
    low = np.full(stats.N_BOOT, 2.0) + np.linspace(-0.1, 0.1, stats.N_BOOT)
    cats = np.array(["c"] * 5)
    worse = [(np.full(5, 2.0), cats), (np.full(5, 2.0), cats)]
    better = [(np.full(5, 3.0), cats), (np.full(5, 3.0), cats)]
    out = stats.analyse_allrounder([low, low + 1.0, None], [True, True, True], [worse, better, None])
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


def test_ranked_models_are_scored_and_compared_on_shared_tasks():
    rng = np.random.default_rng(13)
    shared = rng.uniform(0, 5, 20)
    a = np.concatenate([shared, np.full(8, 5.0), np.full(8, np.nan)])
    b = np.concatenate([shared, np.full(8, np.nan), np.full(8, 0.0)])
    out = stats.analyse_board(np.array([a, b]), ["c"] * 36, [True, True])
    assert out[0]["score"] == out[1]["score"] == pytest.approx(shared.mean())
    assert (out[0]["n_tasks"], out[0]["n_scored"]) == (28, 20)
    assert [o["rank"] for o in out] == [1, 1]


def test_an_unranked_model_does_not_shrink_the_shared_basis():
    full = np.arange(20) % 5.0
    partial = np.concatenate([full[:4], np.full(16, np.nan)])
    out = stats.analyse_board(np.array([full, partial]), _cats(), [True, False])
    assert (out[0]["n_scored"], out[1]["n_scored"]) == (20, 4)


# ---------------------------------------------------------------------------
# Category balance and permutation test
# ---------------------------------------------------------------------------

def test_category_mean_gives_every_category_the_same_weight():
    values = np.array([5.0, 5.0, 5.0, 1.0])
    cats = np.array(["a", "a", "a", "b"])
    assert stats.category_mean(values, cats) == 3.0
    assert stats.category_weights(cats) @ values == pytest.approx(3.0)


@pytest.mark.parametrize("wins, p", [(4, 0.125), (5, 0.0625), (6, 0.03125)])
def test_permutation_p_value_of_wins_without_a_loss(wins, p):
    assert stats.permutation_p_value(np.array([1.0] * wins + [0.0] * 4)) == pytest.approx(p)


@pytest.mark.parametrize("wins, rank", [(5, 1), (6, 2)])
def test_a_rank_gap_needs_six_wins_without_a_loss(wins, rank):
    base = np.full(20, 2.0)
    other = base.copy()
    other[:wins] = 5.0
    out = stats.analyse_board(np.array([base, other]), ["c"] * 20, [True, True])
    assert out[0]["rank"] == rank


def test_sampled_permutation_test_is_deterministic_and_clear():
    diffs = np.full(40, 0.1)
    assert stats.permutation_p_value(diffs) == stats.permutation_p_value(diffs) < 0.001
    mixed = np.array([1.0, -1.0] * 20)
    assert stats.permutation_p_value(mixed) == 1.0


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
