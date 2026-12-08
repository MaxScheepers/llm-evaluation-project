"""
Response models of the API. They document the answers in /docs and make FastAPI check
them: a missing, mistyped or unknown field fails loudly instead of reaching the UI.

The frontend types in frontend/lib/api.ts mirror these models.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict

from scoring.base import FailureType

ModelType = Literal["local", "cloud"]
ResultStatus = Literal["ok", "error", "judge_error"]
ScoringMethod = Literal["final_answer", "label_match", "llm_judge", "unit_tests"]


class ApiModel(BaseModel):
    # Without "forbid", a field added to a query but not here would be dropped silently.
    model_config = ConfigDict(extra="forbid")


class Health(ApiModel):
    status: str


class ActionResult(ApiModel):
    status: str
    message: str


class RegisteredModel(ApiModel):
    id: str
    name: str
    provider: str
    type: ModelType
    created_at: str


class Dataset(ApiModel):
    name: str
    n_tasks: int
    categories: dict[str, int]


class Task(ApiModel):
    # Tasks come straight from the dataset files, which may carry extra keys (notes of
    # the author, for example). Those are not part of the API.
    model_config = ConfigDict(extra="ignore")

    id: str
    dataset: str
    category: str
    prompt: str
    reference_answer: str
    scoring_method: ScoringMethod
    tests: list[str] | None = None  # unit_tests only
    must: list[str] | None = None  # llm_judge only: the judge's checklist
    must_not: list[str] | None = None
    n_valid: int
    avg_score: float | None


class PlanModel(ApiModel):
    model_id: str
    provider: str
    type: ModelType


class RunPlan(ApiModel):
    dataset: str
    models: list[PlanModel]
    categories: list[str]
    tasks: int
    task_ids: list[str]
    repetitions: int
    evaluations: int
    judge_calls: int
    max_extraction_calls: int


class LeaderboardRow(ApiModel):
    """See leaderboard.get_leaderboard for the meaning of the values."""

    model_id: str
    name: str
    type: ModelType
    quality_score: float | None
    format_rate: float | None
    cost_per_1000_usd: float | None
    latency_ms: float | None
    consistency_std: float | None
    n_consistency_tasks: int
    n_valid: int
    n_judge_error: int
    n_total: int
    ranked: bool
    n_tasks: int
    n_tasks_board: int
    n_tasks_scored: int
    shared_basis: bool
    ci_low: float | None
    ci_high: float | None
    rank: int | None
    # Score per category; in the allrounder per dataset.
    breakdown: dict[str, float]
    # Allrounder only; the route leaves them out of the other leaderboards.
    n_datasets: int | None = None
    n_datasets_total: int | None = None


class ExcludedResults(ApiModel):
    """Results that "Last Run" / "All Runs" leave out, by reason."""

    task_changed: int
    judge_changed: int


class CategoryScore(ApiModel):
    category: str
    avg_score: float


class JudgeCheck(ApiModel):
    kind: Literal["must", "must_not"]
    criterion: str
    passed: bool
    evidence: str


class JudgeFields(ApiModel):
    """Results the judge took part in; None otherwise."""

    judge_reasoning: str | None
    judge_model: str | None
    judge_raw: str | None
    judge_checks: list[JudgeCheck] | None


class UnitTestCase(ApiModel):
    test: str
    passed: bool
    error: str | None


class ResultFields(JudgeFields):
    """What every single result carries, together with its task."""

    task_id: str
    category: str
    prompt: str
    reference_answer: str
    run_index: int
    model_answer: str | None
    quality_score: float | None
    latency_ms: float | None
    # Tokens of the answer; cost in USD for cloud calls only. None if not reported.
    prompt_tokens: int | None
    completion_tokens: int | None
    cost_usd: float | None
    judge_cost_usd: float | None
    status: ResultStatus
    error_message: str | None
    task_hash: str | None
    task_changed: bool
    # Why the model stopped; "length" = cut off. None if unknown (older results, failed calls).
    finish_reason: str | None
    # Why points are missing (final_answer, unit_tests); None otherwise.
    score_note: str | None
    failure_type: FailureType | None  # rule results below 5, and empty answers of any method
    unit_tests: list[UnitTestCase] | None  # unit_tests results only


class ModelTaskResult(ResultFields):
    run_id: int


class ModelDetail(ApiModel):
    model_id: str
    category_scores: list[CategoryScore]
    task_results: list[ModelTaskResult]


class Run(ApiModel):
    id: int
    status: Literal["running", "completed", "failed"]
    comparable: bool
    started_at: str  # UTC, "YYYY-MM-DD HH:MM:SS"
    finished_at: str | None
    repetitions: int
    tasks_per_category: int | None
    judge_model: str | None
    judge_prompt_hash: str | None
    dataset: str
    generation_config: dict[str, bool | int | float] | None  # bool first: pydantic would turn False into 0
    scoring_version: int | None


class RunResult(ResultFields):
    id: int
    model_id: str
    model_name: str
    model_type: ModelType


class RunDetail(ApiModel):
    run: Run
    results: list[RunResult]


class RunResultPage(ApiModel):
    n_matching: int  # results that match the filters, on all pages
    results: list[RunResult]


class CostRow(ApiModel):
    """Average cost of one model on one task in the comparable runs of a dataset."""

    model_id: str
    task_id: str
    n: int
    n_cost: int  # results with a reported cost; 0 for local models
    avg_cost_usd: float | None
    avg_judge_cost_usd: float
