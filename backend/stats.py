"""
Uncertainty of leaderboard scores: bootstrap confidence intervals and honest ranks.

Pure functions on numpy arrays, no database access. The unit of resampling is the
task: a model's score per task is first averaged over runs and repetitions (as the
leaderboard does), then tasks are resampled. Result rows are never resampled one by
one, because repetitions of the same task are not independent evidence.

What the intervals mean: the 95% range for the mean if other, similar tasks of the
same categories had been asked. Variation from the judge, the prompt wording and the
model's own randomness is not part of it.

A board is one leaderboard (one dataset and scope). Its scores come as a matrix
(models x tasks) with NaN where a model has no score for a task.
"""

import warnings
import zlib
from typing import Any, Sequence

import numpy as np

# Bootstrap resamples and seed: fixed, so the same data always gives the same ranks.
N_BOOT = 2000
SEED = 42
# Stands in for the dataset name of the pooled board (all datasets together).
_POOLED_BOARD = 0

# Below this many tasks a model gets no interval: the range would be mostly noise.
MIN_TASKS_FOR_CI = 10
# Below this many tasks an interval is shown but flagged as rough.
MIN_TASKS_FOR_FIRM_CI = 20
# Two models are only compared on at least this many shared tasks.
MIN_SHARED_FOR_RANK = 10

# Scores are on 0-5. A model whose task scores are all 0 or 5 is pass/fail.
MAX_SCORE = 5.0

# Two-sided 95%: 2.5th and 97.5th percentile, z for the Wilson interval.
_LOW_PCT, _HIGH_PCT = 2.5, 97.5
_Z95 = 1.959963984540054


def wilson_interval(k: int, n: int, z: float = _Z95) -> tuple[float, float]:
    """
    Wilson score interval for a proportion k/n. Unlike the percentile bootstrap it
    stays sensible at 0/n and n/n, where every resample would give the same value
    and the bootstrap would claim a range of zero width.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * float(np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def board_seed(dataset: str | None) -> list[int]:
    """
    Seed of one board: the fixed SEED plus a stable hash of the dataset name. Every
    board gets its own deterministic random stream. With one shared stream, boards
    with the same category structure would get identical index sets, so the datasets'
    resamples would be correlated and the allrounder intervals and ranks biased.
    crc32 rather than hash(): Python randomises str hashes per process.
    """
    tag = _POOLED_BOARD if dataset is None else zlib.crc32(dataset.encode("utf-8"))
    return [SEED, tag]


def is_binary(scores: np.ndarray) -> bool:
    """True if every score is exactly 0 or the maximum (pass/fail tasks)."""
    return bool(np.all((scores == 0.0) | (scores == MAX_SCORE)))


def resample_indices(categories: Sequence[str], n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """
    Bootstrap index sets (n_boot x tasks) over the task list of one board.

    Stratified by category: within each category tasks are drawn with replacement,
    as many as the category has, so every resample keeps the category mix of the
    dataset (categories are equally sized by design). With a category of fewer than
    2 tasks there is nothing to resample within it, so the draw is unstratified.
    """
    cats = np.asarray(categories)
    n_tasks = len(cats)
    if n_tasks == 0:
        return np.empty((n_boot, 0), dtype=int)
    groups = [np.flatnonzero(cats == c) for c in dict.fromkeys(cats.tolist())]
    if any(len(g) < 2 for g in groups):
        return rng.integers(0, n_tasks, size=(n_boot, n_tasks))
    return np.concatenate(
        [g[rng.integers(0, len(g), size=(n_boot, len(g)))] for g in groups], axis=1
    )


def _nanmean_rows(values: np.ndarray) -> np.ndarray:
    """Mean over the last axis ignoring NaN; NaN where a row has no value at all.
    Written out instead of np.nanmean to avoid its warning for empty rows."""
    present = ~np.isnan(values)
    count = present.sum(axis=-1)
    total = np.where(present, values, 0.0).sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def _nanpercentile(samples: np.ndarray, q: Any, axis: int = -1) -> np.ndarray:
    """Percentile ignoring NaN resamples; NaN if a row has none. numpy warns about
    such all-NaN rows; they are expected (pairs without shared tasks) and handled."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanpercentile(samples, q, axis=axis)


def bootstrap_means(scores: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """
    The model's mean score in every resample. Missing tasks (NaN) are skipped, so a
    model that lacks some tasks of the board uses only its own tasks in each index set.
    """
    return _nanmean_rows(scores[idx])


def percentile_ci(samples: np.ndarray) -> tuple[float, float]:
    """2.5th and 97.5th percentile of the bootstrap means."""
    low, high = _nanpercentile(samples, [_LOW_PCT, _HIGH_PCT])
    return float(low), float(high)


def pairwise_better(matrix: np.ndarray, idx: np.ndarray, min_shared: int = MIN_SHARED_FOR_RANK) -> np.ndarray:
    """
    better[i, j] is True if model j is clearly better than model i on one board.

    Paired bootstrap on the tasks both models have: in every index set (restricted
    to the shared tasks) the mean of x_j - x_i is taken, and j counts as better if
    the 2.5th percentile of these differences is above 0. Pairs with fewer than
    min_shared shared tasks are never "better": there is not enough data to tell.
    A resample that happens to draw none of the shared tasks has no difference; it is
    dropped (NaN, skipped by nanpercentile), so the bootstrap is conditional on at
    least one shared task being drawn.

    Assumption: every pair is tested at 95% on its own, with no correction for
    multiple comparisons. With many models a few spurious rank gaps are possible.
    """
    n_models = matrix.shape[0]
    better = np.zeros((n_models, n_models), dtype=bool)
    for i in range(n_models):
        diff = matrix - matrix[i]                    # NaN where either model lacks the task
        shared = (~np.isnan(diff)).sum(axis=1)
        means = _nanmean_rows(diff[:, idx])          # models x resamples
        low = _nanpercentile(means, _LOW_PCT, axis=1)
        better[i] = (shared >= min_shared) & (low > 0)
        better[i, i] = False
    return better


def better_from_samples(samples: np.ndarray) -> np.ndarray:
    """
    better[i, j] from already paired bootstrap means (models x resamples): j is better
    than i if the 2.5th percentile of samples[j] - samples[i] is above 0.
    Same assumption as pairwise_better: no multiple-comparison correction.
    """
    diffs = samples[None, :, :] - samples[:, None, :]   # [i, j, b] = s_j - s_i
    low = _nanpercentile(diffs, _LOW_PCT, axis=2)
    better = low > 0
    np.fill_diagonal(better, False)
    return better


def ranks_from_better(better: np.ndarray, eligible: Sequence[bool]) -> list[int | None]:
    """
    rank_i = 1 + the number of eligible models clearly better than i. Models that
    cannot be told apart share a rank (a tie). Models that are not eligible get None
    and do not push anyone down.
    """
    elig = np.asarray(eligible, dtype=bool)
    counts = (better & elig[None, :]).sum(axis=1)
    return [int(1 + c) if e else None for c, e in zip(counts, elig)]


def _empty_stats(n_tasks: int) -> dict[str, Any]:
    return {"n_tasks": n_tasks, "ci_low": None, "ci_high": None,
            "ci_rough": False, "rank": None, "samples": None}


def model_interval(scores: np.ndarray, idx: np.ndarray) -> dict[str, Any]:
    """
    Interval of one model on one board. scores has NaN for tasks the model lacks.

    n_tasks < MIN_TASKS_FOR_CI: no interval. Pass/fail scores (all 0 or 5): Wilson
    interval scaled to 0-5, because the bootstrap would collapse to zero width for
    0/n or n/n. Otherwise: percentile bootstrap. samples holds the bootstrap means
    (also in the Wilson case: the allrounder needs paired means, and Wilson is only
    the better display interval); it is None below MIN_TASKS_FOR_CI tasks.
    """
    own = scores[~np.isnan(scores)]
    n = len(own)
    result = _empty_stats(n)
    if n < MIN_TASKS_FOR_CI:
        return result
    result["ci_rough"] = n < MIN_TASKS_FOR_FIRM_CI
    result["samples"] = bootstrap_means(scores, idx)
    if is_binary(own):
        low, high = wilson_interval(int(np.sum(own == MAX_SCORE)), n)
        result["ci_low"], result["ci_high"] = low * MAX_SCORE, high * MAX_SCORE
    else:
        result["ci_low"], result["ci_high"] = percentile_ci(result["samples"])
    return result


def analyse_board(
    matrix: np.ndarray,
    categories: Sequence[str],
    eligible: Sequence[bool],
    n_boot: int = N_BOOT,
    seed: int | Sequence[int] = SEED,
) -> list[dict[str, Any]]:
    """
    Intervals and ranks for every model (row) of one board.

    The index sets are drawn once for the whole board, from a fresh generator with
    the given seed (use board_seed, so each dataset has its own stream), and shared
    by all models: comparisons are paired and the result does not depend on which
    other boards were computed before. eligible marks the
    models that take part in the ranking (the leaderboard's `ranked` flag).
    Returns per model: n_tasks, ci_low, ci_high, ci_rough, rank, samples.
    """
    idx = resample_indices(categories, n_boot, np.random.default_rng(seed))
    out = [model_interval(row, idx) for row in matrix]
    if len(out):
        ranks = ranks_from_better(pairwise_better(matrix, idx), eligible)
        for item, rank in zip(out, ranks):
            item["rank"] = rank
    return out


def analyse_allrounder(
    samples: Sequence[np.ndarray | None], eligible: Sequence[bool]
) -> list[dict[str, Any]]:
    """
    Intervals and ranks across datasets. samples[m] is model m's allrounder means per
    resample: the b-th value is the equal-weight average of its b-th per-dataset means
    (each board's index sets are shared by all models, so this stays paired). It is
    None when the model has no bootstrap means for some dataset (too few tasks there,
    or the dataset is missing); such a model gets no interval and no
    rank, and is not counted when ranking the others.
    Returns per model: ci_low, ci_high, rank.
    """
    has = [s is not None for s in samples]
    out: list[dict[str, Any]] = [
        {"ci_low": None, "ci_high": None, "rank": None} for _ in samples
    ]
    usable = [i for i, h in enumerate(has) if h]
    if not usable:
        return out
    stacked = np.stack([samples[i] for i in usable])
    better = better_from_samples(stacked)
    ranks = ranks_from_better(better, [bool(eligible[i]) for i in usable])
    for pos, i in enumerate(usable):
        low, high = percentile_ci(stacked[pos])
        out[i].update(ci_low=low, ci_high=high, rank=ranks[pos])
    return out
