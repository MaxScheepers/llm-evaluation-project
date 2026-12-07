"""
Statistics of a leaderboard: category-balanced scores, bootstrap confidence intervals and
ranks from paired permutation tests.

Pure functions on numpy arrays, no database access. The unit of analysis is the task: a
model's score per task is first averaged over runs and repetitions. Result rows are never
resampled one by one, because repetitions of the same task are not independent evidence.

A model's score is the mean of its category means, so that every category counts the same
however many of its tasks have results.

A board is one leaderboard (one dataset and scope). Its scores come as a matrix
(models x tasks) with NaN where a model has no score for a task. All ranked models are
scored and compared on the tasks they all have (the shared basis).

What the intervals mean: the 95% range for the score if other, similar tasks of the
same categories had been asked. Variation from the judge, the prompt wording and the
model's own randomness is not part of it.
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
# Two models are only compared on at least this many shared tasks.
MIN_SHARED_FOR_RANK = 10
# A model is clearly better below this two-sided p-value of the paired permutation test.
ALPHA = 0.05
# Up to this many tasks with a difference, every sign pattern is tried (exact test);
# above it, N_PERM random patterns with the fixed SEED.
MAX_EXACT = 14
N_PERM = 20000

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


def category_mean(values: np.ndarray, categories: np.ndarray) -> np.ndarray:
    """
    Mean of the category means over the last axis, ignoring NaN. `categories` has the same
    shape as `values`. NaN where a row has no value at all.
    """
    per_category = [_nanmean_rows(np.where(categories == c, values, np.nan)) for c in np.unique(categories)]
    if not per_category:
        return np.full(values.shape[:-1], np.nan)
    return _nanmean_rows(np.stack(per_category, axis=-1))


def category_weights(categories: np.ndarray) -> np.ndarray:
    """Weight of each task in the mean of category means (they add up to 1)."""
    _, inverse, counts = np.unique(categories, return_inverse=True, return_counts=True)
    return 1.0 / (counts[inverse] * len(counts))


def bootstrap_means(scores: np.ndarray, idx: np.ndarray, categories: np.ndarray) -> np.ndarray:
    """
    The model's category-balanced score in every resample. Missing tasks (NaN) are skipped,
    so a model that lacks some tasks uses only its own tasks in each index set.
    """
    return category_mean(scores[idx], categories[idx])


def percentile_ci(samples: np.ndarray) -> tuple[float, float]:
    """2.5th and 97.5th percentile of the bootstrap means, ignoring empty resamples."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        low, high = np.nanpercentile(samples, [_LOW_PCT, _HIGH_PCT])
    return float(low), float(high)


def permutation_p_value(weighted_diffs: np.ndarray) -> float:
    """
    Two-sided paired permutation (sign flip) test of the sum of weighted task differences.
    If two models were equally good, each difference could as well have the other sign.
    Tasks without a difference carry no information.
    """
    d = weighted_diffs[np.abs(weighted_diffs) > 1e-12]
    n = len(d)
    if n == 0:
        return 1.0
    observed = abs(d.sum()) - 1e-9
    if n <= MAX_EXACT:
        flips = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
        return float(np.mean(np.abs((1 - 2 * flips) @ d) >= observed))
    signs = np.random.default_rng(SEED).choice((-1.0, 1.0), size=(N_PERM, n))
    return float((1 + np.sum(np.abs(signs @ d) >= observed)) / (N_PERM + 1))


def _is_better(weighted_diffs: np.ndarray) -> bool:
    """True if the differences (other minus own) show clearly that the other is better."""
    return bool(weighted_diffs.sum() > 0 and permutation_p_value(weighted_diffs) < ALPHA)


# One model's tasks on one board: (scores with NaN where not used, categories).
BoardTasks = tuple[np.ndarray, np.ndarray]


def pairwise_better(models: Sequence[Sequence[BoardTasks]], min_shared: int = MIN_SHARED_FOR_RANK) -> np.ndarray:
    """
    better[i, j] is True if model j is clearly better than model i.

    models[m] lists model m's tasks per board (one board, or one per dataset for the
    allrounder, all models in the same order). Pairs are compared on the tasks both have,
    weighted like the score: categories count the same within a board, boards the same
    among each other. Pairs with fewer than min_shared shared tasks, or without any on
    some board, are never "better": there is not enough data to tell.

    Assumption: every pair is tested on its own, with no correction for multiple
    comparisons. With many models a few spurious rank gaps are possible.
    """
    n = len(models)
    better = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for j in range(i + 1, n):
            diffs, shared = [], []
            for (a, categories), (b, _) in zip(models[i], models[j]):
                both = ~np.isnan(a) & ~np.isnan(b)
                shared.append(int(both.sum()))
                diffs.append((b[both] - a[both]) * category_weights(categories[both]) / len(models[i]))
            if sum(shared) < min_shared or min(shared) == 0:
                continue
            weighted = np.concatenate(diffs)
            better[i, j] = _is_better(weighted)
            better[j, i] = _is_better(-weighted)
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


def model_interval(scores: np.ndarray, idx: np.ndarray, categories: Sequence[str]) -> dict[str, Any]:
    """
    Score and interval of one model. scores has NaN for tasks that do not count.

    Fewer than MIN_TASKS_FOR_CI tasks: no interval. Pass/fail scores (all 0 or 5): Wilson
    interval scaled to 0-5, because the bootstrap would collapse to zero width for 0/n or
    n/n. Wilson ignores category weights, so with mixed results and unequal categories the
    bootstrap is used. samples holds the bootstrap means (also in the Wilson case: the
    allrounder needs them); it is None below MIN_TASKS_FOR_CI tasks.
    """
    cats = np.asarray(categories)
    used = ~np.isnan(scores)
    own = scores[used]
    n = len(own)
    result: dict[str, Any] = {"n_scored": n, "score": None, "ci_low": None, "ci_high": None, "samples": None}
    if n == 0:
        return result
    result["score"] = float(category_mean(scores, cats))
    if n < MIN_TASKS_FOR_CI:
        return result
    result["samples"] = bootstrap_means(scores, idx, cats)
    balanced = len(set(np.unique(cats[used], return_counts=True)[1].tolist())) == 1
    if is_binary(own) and (balanced or len(np.unique(own)) == 1):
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
    Scores, intervals and ranks for every model (row) of one board.

    The shared basis are the tasks every eligible model has. Eligible models (the
    leaderboard's `ranked` flag) are scored and compared on it only. Other models are
    scored on their part of it. A model without any such task (or a board without a shared
    basis) is scored on all its own tasks, with on_basis False and no rank.

    The index sets are drawn once per task set from a generator with the given seed (use
    board_seed, so each dataset has its own stream), so eligible models are resampled
    alike and the result does not depend on which other boards were computed before.
    Returns per model: n_tasks (own), n_scored, on_basis, score, ci_low, ci_high, rank,
    samples and values (the scored tasks, NaN elsewhere).
    """
    cats = np.asarray(categories)
    elig = np.asarray(eligible, dtype=bool)
    present = ~np.isnan(matrix)
    shared = present[elig].all(axis=0) if elig.any() else np.zeros(len(cats), dtype=bool)

    out = []
    for row, has in zip(matrix, present):
        on_basis = bool((has & shared).any())
        columns = np.flatnonzero(shared if on_basis else has)
        values = np.full(len(cats), np.nan)
        values[columns] = row[columns]
        local = resample_indices(cats[columns], n_boot, np.random.default_rng(seed))
        item = model_interval(values, columns[local], cats)
        item.update(n_tasks=int(has.sum()), on_basis=on_basis, values=values)
        out.append(item)

    ranked = [bool(e) and item["on_basis"] for e, item in zip(elig, out)]
    ranks = ranks_from_better(pairwise_better([[(item["values"], cats)] for item in out]), ranked) if out else []
    for item, rank in zip(out, ranks):
        item["rank"] = rank
    return out


def analyse_allrounder(
    samples: Sequence[np.ndarray | None],
    eligible: Sequence[bool],
    tasks: Sequence[Sequence[BoardTasks] | None],
) -> list[dict[str, Any]]:
    """
    Intervals and ranks across datasets. samples[m] is model m's allrounder means per
    resample (the equal-weight average of its per-dataset means), tasks[m] its scored tasks
    per dataset. Both are None when the model lacks bootstrap means for some dataset (too
    few tasks there, or the dataset is missing); such a model gets no interval and no rank,
    and is not counted when ranking the others.
    Returns per model: ci_low, ci_high, rank.
    """
    out: list[dict[str, Any]] = [{"ci_low": None, "ci_high": None, "rank": None} for _ in samples]
    usable = [i for i, s in enumerate(samples) if s is not None and tasks[i] is not None]
    if not usable:
        return out
    ranks = ranks_from_better(pairwise_better([tasks[i] for i in usable]), [bool(eligible[i]) for i in usable])
    for i, rank in zip(usable, ranks):
        low, high = percentile_ci(samples[i])
        out[i].update(ci_low=low, ci_high=high, rank=rank)
    return out
