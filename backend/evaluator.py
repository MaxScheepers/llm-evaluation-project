"""
Orchestrates a full evaluation run across all models and tasks.

Flow:
  1. Load the chosen dataset from data/datasets/<name>.json and upsert all datasets into DB.
  2. Register all models in DB.
  3. For each model × task × repetition, concurrently within the provider limits:
       - Call model.generate(prompt)
       - Score the answer
       - Persist the result
  4. Mark the run as completed.
"""

import asyncio
import hashlib
import json
import logging
import time
from typing import Any

from config import (
    DATASETS_DIR,
    DEFAULT_REPETITIONS,
    DEFAULT_TASKS_PER_CATEGORY,
    GENERATION_CONFIG,
    JUDGE_MODEL,
    JUDGE_PROVIDER,
    JUDGE_SLOT,
    PROVIDER_LIMITS,
)
from database import (
    count_comparable_runs,
    create_run,
    finish_run,
    get_all_tasks,
    get_judge_errors,
    get_run,
    get_task_coverage,
    init_db,
    insert_result,
    task_hash,
    task_rubric,
    update_scored_result,
    upsert_model,
    upsert_tasks,
)
from models import BaseModel, EmptyAnswerError, build_default_models
from openrouter_client import api_key
from retry import attempts_for, with_retry
from scoring import (
    JUDGE_METHODS,
    JUDGE_PROMPT_HASH,
    RULE_METHODS,
    SCORING_METHODS,
    SCORING_VERSION,
    JudgeError,
    ScoredAnswer,
    may_call_judge,
    score_detailed,
    warm_up_judge,
)

REQUIRED_TASK_KEYS = {"id", "category", "prompt", "reference_answer", "scoring_method"}

log = logging.getLogger("evaluator")


class UnknownDatasetError(ValueError):
    """The requested dataset does not exist."""


def load_datasets() -> dict[str, list[dict[str, Any]]]:
    """
    All datasets by name, each task tagged with its dataset. Task ids must be unique
    across datasets, because results refer to a task by its id alone.
    """
    datasets: dict[str, list[dict[str, Any]]] = {}
    owner: dict[str, str] = {}
    for path in sorted(DATASETS_DIR.glob("*.json")):
        name = path.stem
        with open(path, "r", encoding="utf-8") as f:
            tasks = json.load(f)
        for task in tasks:
            missing = REQUIRED_TASK_KEYS - task.keys()
            if missing:
                raise ValueError(f"Dataset {name!r}: task {task.get('id')!r} lacks {sorted(missing)}")
            if task["scoring_method"] not in SCORING_METHODS:
                raise ValueError(
                    f"Dataset {name!r}: task {task['id']!r} has unknown scoring_method "
                    f"{task['scoring_method']!r}; expected one of {SCORING_METHODS}"
                )
            if task["scoring_method"] == "label_match" and not task["reference_answer"].strip():
                raise ValueError(f"Dataset {name!r}: label_match task {task['id']!r} has no label")
            # Checked for every task that has the field, not only unit_tests ones: tests are
            # stored and hashed for any task, and a malformed value would crash there.
            if (task["scoring_method"] == "unit_tests" or "tests" in task) and not _string_list(task.get("tests")):
                raise ValueError(
                    f"Dataset {name!r}: task {task['id']!r} needs 'tests' as a non-empty "
                    "list of assert statements (strings)"
                )
            if task["id"] in owner:
                raise ValueError(
                    f"Task id {task['id']!r} is in both dataset {owner[task['id']]!r} and {name!r}; "
                    "ids must be unique across datasets."
                )
            if task["scoring_method"] == "llm_judge" and not (
                _string_list(task.get("must")) and
                ("must_not" not in task or task["must_not"] == [] or _string_list(task["must_not"]))
            ):
                raise ValueError(
                    f"Dataset {name!r}: llm_judge task {task['id']!r} needs a checklist: 'must' as a "
                    "non-empty list of strings and optionally 'must_not' as a list of strings"
                )
            owner[task["id"]] = name
        datasets[name] = [{**task, "dataset": name} for task in tasks]
    return datasets


def _string_list(value: Any) -> bool:
    """A non-empty list of non-empty strings (unit tests, checklist items)."""
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(item, str) and item.strip() for item in value)
    )


def load_tasks(dataset: str) -> list[dict[str, Any]]:
    datasets = load_datasets()
    if dataset not in datasets:
        raise UnknownDatasetError(f"Unknown dataset {dataset!r}. Available: {sorted(datasets)}")
    return datasets[dataset]


def sync_tasks() -> None:
    """Write the tasks of every dataset into the database (the files are the source of truth)."""
    upsert_tasks([task for tasks in load_datasets().values() for task in tasks], retire_others=True)


def _rotation_key(task_id: str, coverage: dict[str, int], salt: int) -> tuple[int, str]:
    """
    Least covered first. Ties are broken by a hash instead of the id, so the order changes
    from run to run (salt = finished runs) but is the same for plan_run and run_evaluation.
    """
    tie = hashlib.sha256(f"{task_id}:{salt}".encode()).hexdigest()
    return coverage.get(task_id, 0), tie


def _limit_tasks(
    tasks: list[dict[str, Any]],
    n: int | None,
    coverage: dict[str, int] | None = None,
    salt: int = 0,
) -> list[dict[str, Any]]:
    """
    Keep at most n tasks per category: the ones covered least so far (see _rotation_key).
    The input order is kept, so the result stays grouped by category.
    """
    if n is None:
        return tasks
    coverage = coverage or {}
    per_category: dict[str, list[dict[str, Any]]] = {}
    for t in tasks:
        per_category.setdefault(t["category"], []).append(t)
    chosen: set[str] = set()
    for group in per_category.values():
        group.sort(key=lambda t: _rotation_key(t["id"], coverage, salt))
        chosen.update(t["id"] for t in group[:n])
    return [t for t in tasks if t["id"] in chosen]


def _task_rotation(dataset: str) -> tuple[dict[str, int], int]:
    """Coverage per task and the tie-break salt for a limited run of `dataset`."""
    return get_task_coverage(dataset), count_comparable_runs(dataset)


async def _evaluate_single(
    model: BaseModel,
    task: dict[str, Any],
    run_id: int,
    run_index: int,
    sems: dict[str, asyncio.Semaphore],
) -> None:
    """Run one model on one task (one repetition). Concurrency is limited per provider."""
    base = dict(
        run_id=run_id, model_id=model.model_id, task_id=task["id"], run_index=run_index,
        task_hash=task_hash(task),
    )

    # 1. Model call, under its provider's limit. An empty answer is the model's failure:
    #    it scores 0 like a wrong answer. Any other failure (after retries) is an 'error'
    #    row: no answer, nothing measured, the task does not count for this model.
    try:
        # The slot is held during retry backoff on purpose: it also paces other calls to a
        # provider that is currently rate-limiting.
        async with sems[model.provider]:
            response = await with_retry(
                lambda: model.generate(task["prompt"]),
                attempts=attempts_for(model.provider),
                label=f"{model.model_id} task={task['id']}",
            )
    except EmptyAnswerError as exc:
        log.warning("empty answer, scored 0: model=%s  task=%s  rep=%d — %s",
                    model.model_id, task["id"], run_index, exc)
        insert_result(
            **base, model_answer="", correctness_score=0.0, latency_ms=exc.latency_ms,
            finish_reason=exc.finish_reason, **exc.usage,
            score_details=ScoredAnswer(0.0, note=str(exc), failure_type="empty_answer").details(),
        )
        return
    except Exception as exc:
        log.error("model=%s  task=%s  rep=%d — %s", model.model_id, task["id"], run_index, exc)
        insert_result(
            **base, model_answer=None, correctness_score=None, latency_ms=None,
            status="error", error_message=f"{type(exc).__name__}: {exc}",
            **getattr(exc, "usage", {}),  # an empty answer may have been billed
        )
        return

    base.update(
        finish_reason=response.finish_reason, prompt_tokens=response.prompt_tokens,
        completion_tokens=response.completion_tokens, cost_usd=response.cost_usd,
    )
    if response.finish_reason == "length":
        log.warning("answer cut off at the output limit: model=%s  task=%s", model.model_id, task["id"])

    # 2. Scoring. The answer is valid even if scoring fails, so keep it.
    #    The judge takes its own slot (JUDGE_SLOT). The model slot above is
    #    already released, so slots are never held while waiting for another one.
    judged = False
    try:
        judged = may_call_judge(task["scoring_method"], task["reference_answer"], response.text)
        if judged:
            async with sems[JUDGE_SLOT]:
                scored = await _score(task, response.text)
        else:
            scored = await _score(task, response.text)
    except Exception as exc:
        status = "judge_error" if isinstance(exc, JudgeError) else "error"
        log.error("scoring failed model=%s  task=%s  rep=%d — %s", model.model_id, task["id"], run_index, exc)
        insert_result(
            **base, model_answer=response.text, correctness_score=None,
            latency_ms=response.latency_ms,
            status=status, error_message=f"{type(exc).__name__}: {exc}",
            judge_model=JUDGE_MODEL if judged else None,
            judge_raw=exc.raw if isinstance(exc, JudgeError) else None,
            judge_cost_usd=exc.cost_usd if isinstance(exc, JudgeError) else None,
        )
        return

    insert_result(
        **base, model_answer=response.text, latency_ms=response.latency_ms, **_score_fields(scored),
    )
    log.info(
        "%-30s  task=%-15s  rep=%d  score=%.2f  latency=%dms",
        model.model_id, task["id"], run_index, scored.score, response.latency_ms,
    )


def _score_fields(scored: ScoredAnswer) -> dict[str, Any]:
    """The columns of a scored result. The status stays 'ok': a low score is not an error."""
    detail = scored.judge
    read = detail or scored.extraction  # whichever the judge produced
    return dict(
        correctness_score=scored.score,
        score_details=scored.details(),  # why points are missing
        judge_reasoning=detail.reasoning if detail else None,
        judge_model=read.model if read else None,
        judge_raw=read.raw if read else None,
        judge_cost_usd=read.cost_usd if read else None,
    )


def _add_costs(*costs: float | None) -> float | None:
    known = [c for c in costs if c is not None]
    return sum(known) if known else None


async def rescore_judge_errors(run_id: int, sems: dict[str, asyncio.Semaphore] | None = None) -> tuple[int, int]:
    """
    Score the results of a run that the judge failed on again, from their stored answers:
    no model is called. A result that now gets a score becomes 'ok'; one that fails again
    stays 'judge_error' with the new error. The judge costs of all attempts add up.

    Only for a run whose judge, judge prompt and scoring version are today's, and only
    for results whose task is unchanged: otherwise the new score would mix two judges or
    two task versions in one run. Returns (rescored, still failing).
    """
    run = get_run(run_id)
    if run is None:
        raise ValueError(f"Run {run_id} not found")
    if (run["judge_model"], run["judge_prompt_hash"], run["scoring_version"]) != (
        JUDGE_MODEL, JUDGE_PROMPT_HASH, SCORING_VERSION
    ):
        raise ValueError(
            f"Run {run_id} was scored with judge {run['judge_model']!r}, prompt "
            f"{run['judge_prompt_hash']!r}, scoring version {run['scoring_version']}; today's are "
            f"{JUDGE_MODEL!r}, {JUDGE_PROMPT_HASH!r}, {SCORING_VERSION}. Rescoring would mix them."
        )
    tasks = {t["id"]: t for t in get_all_tasks()}
    slot = (sems or {}).get(JUDGE_SLOT) or asyncio.Semaphore(PROVIDER_LIMITS.get(JUDGE_SLOT, 1))

    async def rescore(row: dict[str, Any]) -> bool:
        task = tasks.get(row["task_id"])
        if task is None or (row["task_hash"] is not None and task_hash(task) != row["task_hash"]):
            log.warning("result %d not rescored: task %s changed since the run", row["id"], row["task_id"])
            return False
        try:
            async with slot:
                scored = await _score(task, row["model_answer"])
        except JudgeError as exc:
            update_scored_result(
                row["id"], status="judge_error", error_message=f"{type(exc).__name__}: {exc}",
                judge_raw=exc.raw, judge_cost_usd=_add_costs(row["judge_cost_usd"], exc.cost_usd),
            )
            return False
        fields = _score_fields(scored)
        fields["judge_cost_usd"] = _add_costs(row["judge_cost_usd"], fields["judge_cost_usd"])
        update_scored_result(row["id"], status="ok", error_message=None, **fields)
        return True

    rows = get_judge_errors(run_id)
    outcomes = await asyncio.gather(*(rescore(row) for row in rows))
    rescored = sum(outcomes)
    if rows:
        log.info("Run #%d: %d of %d judge errors rescored", run_id, rescored, len(rows))
    return rescored, len(rows) - rescored


async def _evaluate_all(
    models: list[BaseModel],
    tasks: list[dict[str, Any]],
    run_id: int,
    repetitions: int,
    sems: dict[str, asyncio.Semaphore],
) -> None:
    """
    Run every model x task x repetition concurrently, limited by the per-provider semaphores.
    If one of them raises (model and scoring errors are stored as result rows, so this means
    something like a failed database write), the TaskGroup cancels all others: a failed run
    must not keep calling models or storing results. The first error is re-raised as it is.
    """
    try:
        async with asyncio.TaskGroup() as group:
            for model in models:
                for task in tasks:
                    for rep in range(repetitions):
                        group.create_task(_evaluate_single(model, task, run_id, rep, sems))
    except ExceptionGroup as errors:
        raise errors.exceptions[0] from errors


async def _warm_up(models: list[BaseModel], include_judge: bool) -> None:
    """
    Load the first local model and the judge before the run, so the first calls are not
    slowed by model loading. Only the first Ollama model: on 16 GB, loading further models
    would push the earlier ones out of memory again. A failure is logged and ignored: the
    run still works, only the first latency may include the load time.
    """
    first_local = [m for m in models if m.provider == "ollama"][:1]
    steps: list[tuple[str, Any]] = [(m.model_id, m.warm_up) for m in first_local]
    if include_judge:
        steps.append(("judge", warm_up_judge))
    for name, step in steps:
        started = time.perf_counter()
        try:
            await step()
        except Exception as exc:
            log.warning("warm-up of %s failed (%s: %s), continuing", name, type(exc).__name__, exc)
        else:
            log.info("warm-up of %s took %.1fs", name, time.perf_counter() - started)


async def _score(task: dict[str, Any], model_answer: str) -> ScoredAnswer:
    return await score_detailed(
        method=task["scoring_method"],
        question=task["prompt"],
        reference=task["reference_answer"],
        model_answer=model_answer,
        tests=task.get("tests"),
        rubric=task_rubric(task),
    )


def _select_run_tasks(
    file_tasks: list[dict[str, Any]],
    db_tasks: list[dict[str, Any]],
    n: int | None,
    dataset: str | None = None,
) -> list[dict[str, Any]]:
    """
    The tasks a run uses. The dataset file is the source of truth: a task removed from it
    can still sit in the database (upsert never deletes), and is skipped here. Sorted by
    (category, id) like database.get_all_tasks(). With a limit n, each category keeps the
    n tasks of `dataset` covered least by comparable runs so far (reads the database).
    """
    current_ids = {t["id"] for t in file_tasks}
    current = sorted(
        (t for t in db_tasks if t["id"] in current_ids),
        key=lambda t: (t["category"], t["id"]),
    )
    if n is None or dataset is None:
        return _limit_tasks(current, n)
    coverage, salt = _task_rotation(dataset)
    return _limit_tasks(current, n, coverage, salt)


def plan_run(
    models: list[BaseModel],
    repetitions: int,
    tasks_per_category: int | None,
    dataset: str,
) -> dict[str, Any]:
    """
    Describe what a run would do, without running it. Uses the same task selection as
    run_evaluation, so the tasks match the real run as long as no run finishes in between.
    """
    file_tasks = load_tasks(dataset)
    selected = _select_run_tasks(file_tasks, file_tasks, tasks_per_category, dataset)
    judge_tasks = sum(1 for t in selected if t["scoring_method"] == "llm_judge")
    rule_tasks = sum(1 for t in selected if t["scoring_method"] in RULE_METHODS)
    return {
        "dataset": dataset,
        "models": [{"model_id": m.model_id, "provider": m.provider, "type": m.model_type} for m in models],
        "categories": sorted({t["category"] for t in selected}),
        "tasks": len(selected),
        "task_ids": [t["id"] for t in selected],
        "repetitions": repetitions,
        "evaluations": len(models) * len(selected) * repetitions,
        "judge_calls": len(models) * judge_tasks * repetitions,
        # Upper limit: the judge is only asked about badly formatted answers.
        "max_extraction_calls": len(models) * rule_tasks * repetitions,
    }


async def run_evaluation(
    dataset: str,
    models: list[BaseModel] | None = None,
    limits: dict[str, int] | None = None,
    repetitions: int = DEFAULT_REPETITIONS,
    tasks_per_category: int | None = DEFAULT_TASKS_PER_CATEGORY,
    warm_up: bool = True,
) -> int:
    """
    Run a full evaluation. Returns the run_id of the completed run.

    Args:
        dataset:              Name of the task dataset to run (a file in data/datasets).
        models:               Override the default model list (useful for testing).
        limits:               Max simultaneous calls per provider (default PROVIDER_LIMITS).
        repetitions:          How many times each task is run per model.
        tasks_per_category:   Max tasks per category (None = all); the least covered ones are taken.
        warm_up:              Load local models and the judge before the run starts.
    """
    init_db()

    if models is None:
        models = build_default_models()

    # Sync DB with current model list
    for m in models:
        upsert_model(m.model_id, m.model_id, m.provider, m.model_type)

    # Load and sync tasks (all datasets go into DB; the run uses a limited subset of one)
    raw_tasks = load_tasks(dataset)
    sync_tasks()
    tasks = _select_run_tasks(raw_tasks, get_all_tasks(), tasks_per_category, dataset)

    # Rule tasks count too: a badly formatted answer is read by the judge.
    uses_judge = any(t["scoring_method"] in JUDGE_METHODS for t in tasks)
    if uses_judge and JUDGE_PROVIDER == "openrouter" and not api_key():
        # Fail before any model call: without a key every judged result would end as an error.
        raise EnvironmentError("JUDGE_PROVIDER=openrouter needs OPENROUTER_API_KEY")
    run_id = create_run(
        repetitions, tasks_per_category,
        judge_model=JUDGE_MODEL if uses_judge else None,
        dataset=dataset,
        judge_prompt_hash=JUDGE_PROMPT_HASH if uses_judge else None,
        generation_config=GENERATION_CONFIG,
        scoring_version=SCORING_VERSION,
    )
    log.info(
        "Run #%d started — dataset %s, %d models × %d tasks × %d reps",
        run_id, dataset, len(models), len(tasks), repetitions,
    )

    # One semaphore per provider. Unknown providers get 1 slot.
    effective = {**PROVIDER_LIMITS, **(limits or {})}
    providers = {m.provider for m in models} | {JUDGE_SLOT}
    sems = {p: asyncio.Semaphore(effective.get(p, 1)) for p in providers}

    try:
        if warm_up:
            await _warm_up(models, include_judge=uses_judge)
        await _evaluate_all(models, tasks, run_id, repetitions, sems)
        if uses_judge:
            # One more pass for answers the judge failed on (mostly rate limits): by now
            # the rest of the run is done, so the judge's provider is no longer busy.
            await rescore_judge_errors(run_id, sems)
        finish_run(run_id, "completed")
        log.info("Run #%d completed.", run_id)
    except Exception as exc:
        finish_run(run_id, "failed")
        log.error("Run #%d failed: %s", run_id, exc)
        raise

    return run_id
