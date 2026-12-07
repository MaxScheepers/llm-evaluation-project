const BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

/** "last" = latest completed run, "all" = every run together. */
export type Scope = "last" | "all";

/**
 * What the leaderboard and the model pages show.
 * dataset null = the last run (scope "last") or the allrounder (scope "all"). run set = exactly that run
 * (then scope is ignored; a single run always belongs to one dataset).
 */
export interface View {
  dataset: string | null;
  scope: Scope;
  run: number | null;
}

/** Query string for a view, e.g. "dataset=basic&run=4". Used by API calls and by links. */
export function viewQuery(view: View): string {
  const params = new URLSearchParams();
  if (view.dataset !== null) params.set("dataset", view.dataset);
  if (view.dataset !== null && view.run !== null) params.set("run", String(view.run));
  else params.set("scope", view.scope);
  return params.toString();
}

export interface RegisteredModel {
  id: string;
  name: string;
  provider: string;
  type: "local" | "cloud";
  created_at: string;
}

export interface ModelRow {
  model_id: string;
  name: string;
  type: "local" | "cloud";
  /** 0-5: mean of the category means over the tasks all ranked models have.
   *  null when the model has no valid result at all (it is then listed unranked). */
  quality_score: number | null;
  /** Rule-scored tasks: share of answers in the requested format (0-1). null without such tasks. */
  format_rate: number | null;
  /** USD per 1000 tasks. Cloud models only; null for local models or unknown cost. */
  cost_per_1000_usd: number | null;
  latency_ms: number | null;
  /** Std across repetitions: a determinism check, not part of quality_score.
   *  null when no run with >= 3 repetitions has a task with >= 2 valid repetitions. */
  consistency_std: number | null;
  n_consistency_tasks: number;
  /** Valid (status "ok") and total result rows. Only valid rows enter the statistics. */
  n_valid: number;
  /** Results the judge could not score. They do not count against the model's rank. */
  n_judge_error: number;
  n_total: number;
  /** false when too many results failed (or, in the allrounder, a dataset is missing):
   *  the model is listed after the ranked ones and gets no rank number. */
  ranked: boolean;
  /** Tasks of this model with a valid result; allrounder: summed. */
  n_tasks: number;
  /** All tasks with a result on this board. */
  n_tasks_board: number;
  /** Tasks the quality score is computed from. */
  n_tasks_scored: number;
  /** false: no task shared with all ranked models, so the score covers other tasks. */
  shared_basis: boolean;
  /** 95% bootstrap range of quality_score over tasks. null below 10 tasks
   *  (allrounder: unless every dataset has a bootstrap range). */
  ci_low: number | null;
  ci_high: number | null;
  /** 1 + number of models clearly better (paired permutation test). Equal ranks are ties.
   *  null for unranked models (and, in the allrounder, models without a range). */
  rank: number | null;
  /** Mean score per category on the tasks of quality_score; in the allrounder per dataset. */
  breakdown: Record<string, number>;
  /** Allrounder only: how many datasets the average covers. */
  n_datasets?: number;
  n_datasets_total?: number;
}

/** Results that "Last Run" / "All Datasets" leave out, by reason. */
export interface ExcludedResults {
  /** The task was edited or removed after the result was made. */
  task_changed: number;
  /** Scored by another judge model or judge prompt. */
  judge_changed: number;
}

export type ResultStatus = "ok" | "error" | "judge_error";

/** Why a result lost points. "missing_line" and "extra_text" are format failures of
 *  final_answer and label_match (3 points with the right value, else 0); "empty_answer"
 *  (any method) means the model returned no text and scores 0. */
export type FailureType = "missing_line" | "extra_text" | "wrong_value" | "empty_answer";

export interface UnitTestCase {
  test: string;
  passed: boolean;
  error: string | null;
}

/** One checklist item as the judge decided it. */
export interface JudgeCheck {
  kind: "must" | "must_not";
  criterion: string;
  passed: boolean;
  evidence: string;
}

/** Judge data of one result; null unless the judge took part. */
export interface JudgeFields {
  judge_reasoning: string | null;
  judge_model: string | null;
  judge_raw: string | null;
  judge_checks: JudgeCheck[] | null;
}

export interface ModelDetail {
  model_id: string;
  category_scores: { category: string; avg_score: number }[];
  task_results: (JudgeFields & {
    task_id: string;
    category: string;
    prompt: string;
    reference_answer: string;
    run_id: number;
    run_index: number;
    model_answer: string | null;
    /** null for rows that failed (status is not "ok"). */
    quality_score: number | null;
    latency_ms: number | null;
    prompt_tokens: number | null;
    completion_tokens: number | null;
    cost_usd: number | null;
    judge_cost_usd: number | null;
    status: ResultStatus;
    error_message: string | null;
    /** true when the task was edited after this result was made. */
    task_changed: boolean;
    /** Why the model stopped; "length" = cut off at the output limit. null if unknown. */
    finish_reason: string | null;
    /** Why points are missing (final_answer, unit_tests); null otherwise. */
    score_note: string | null;
    failure_type: FailureType | null;
    /** unit_tests results only; null otherwise. */
    unit_tests: UnitTestCase[] | null;
  })[];
}

export interface Run {
  id: number;
  status: "running" | "completed" | "failed";
  /** Counts in "Last Run" / "All Datasets": completed and scored with the current formulas. */
  comparable: boolean;
  started_at: string;
  finished_at: string | null;
  repetitions: number;
  /** null = all tasks. */
  tasks_per_category: number | null;
  /** null = the run used no llm_judge task. */
  judge_model: string | null;
  /** Fingerprint of the judge prompt used; null when the run used no judge. */
  judge_prompt_hash: string | null;
  dataset: string;
  /** Sampling settings of the tested models; null for runs that did not record them. */
  generation_config: Record<string, number | boolean> | null;
  /** Version of the scoring formulas; null = before versioning (v1). */
  scoring_version: number | null;
}

/** One result of a run, with its model and task. */
export interface RunResult extends JudgeFields {
  id: number;
  model_id: string;
  model_name: string;
  model_type: "local" | "cloud";
  task_id: string;
  category: string;
  prompt: string;
  reference_answer: string;
  run_index: number;
  model_answer: string | null;
  quality_score: number | null;
  latency_ms: number | null;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  cost_usd: number | null;
  judge_cost_usd: number | null;
  status: ResultStatus;
  error_message: string | null;
  task_hash: string | null;
  task_changed: boolean;
  /** Why the model stopped; "length" = cut off at the output limit. null if unknown. */
  finish_reason: string | null;
  /** Why points are missing (final_answer, unit_tests); null otherwise. */
  score_note: string | null;
  failure_type: FailureType | null;
  /** unit_tests results only; null otherwise. */
  unit_tests: UnitTestCase[] | null;
}

export interface RunDetail {
  run: Run;
  results: RunResult[];
}

export interface Dataset {
  name: string;
  n_tasks: number;
  categories: Record<string, number>;
}

export interface Task {
  id: string;
  dataset: string;
  category: string;
  prompt: string;
  reference_answer: string;
  scoring_method: "final_answer" | "label_match" | "llm_judge" | "unit_tests";
  /** unit_tests only: the assert statements the model's code must pass. */
  tests?: string[];
  /** llm_judge only: the judge's checklist. */
  must?: string[];
  must_not?: string[];
  /** Valid results over all runs and the average score; null without results. */
  n_valid: number;
  avg_score: number | null;
}

export interface RunConfig {
  dataset: string;
  repetitions: number;
  tasks_per_category: number;
}

export interface RunPlan {
  dataset: string;
  models: { model_id: string; provider: string; type: "local" | "cloud" }[];
  categories: string[];
  tasks: number;
  task_ids?: string[];
  repetitions: number;
  evaluations: number;
  judge_calls: number;
  /** Upper limit of extra judge calls for badly formatted answers. */
  max_extraction_calls: number;
}

/** A failed request. status is null when no answer came back (backend down, network). */
export class ApiError extends Error {
  constructor(
    readonly status: number | null,
    message: string,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

/** What to tell the user about a failed request. */
export function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/** fetch against the backend; throws ApiError unless the response is ok. */
async function request(path: string, init?: RequestInit): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(`${BASE}${path}`, init);
  } catch {
    throw new ApiError(null, `Could not reach the backend at ${BASE}. Is it running?`);
  }
  if (!response.ok) {
    // FastAPI puts the reason into "detail" (a text; a list for validation errors).
    const body: { detail?: unknown } | null = await response.json().catch(() => null);
    const detail = typeof body?.detail === "string" ? body.detail : `${path} failed (${response.status}).`;
    throw new ApiError(response.status, detail);
  }
  return response;
}

async function getJson<T>(path: string): Promise<T> {
  return (await request(path)).json();
}

export const api = {
  leaderboard: (view: View): Promise<ModelRow[]> => getJson(`/results?${viewQuery(view)}`),

  excludedResults: (view: View): Promise<ExcludedResults> => getJson(`/excluded-results?${viewQuery(view)}`),

  modelDetail: (id: string, view: View): Promise<ModelDetail> =>
    getJson(`/results/${encodeURIComponent(id)}?${viewQuery(view)}`),

  models: (): Promise<RegisteredModel[]> => getJson("/models"),

  datasets: (): Promise<Dataset[]> => getJson("/datasets"),

  tasks: (dataset: string | null): Promise<Task[]> =>
    getJson(dataset === null ? "/tasks" : `/tasks?dataset=${encodeURIComponent(dataset)}`),

  runs: (): Promise<Run[]> => getJson("/runs"),

  runDetail: (id: number): Promise<RunDetail> => getJson(`/runs/${id}`),

  runPlan: (config: RunConfig): Promise<RunPlan> =>
    getJson(
      `/run/plan?dataset=${encodeURIComponent(config.dataset)}&repetitions=${config.repetitions}` +
        `&tasks_per_category=${config.tasks_per_category}`,
    ),

  /** "busy": a run is already in progress (started in another tab, for example). */
  triggerRun: async (config: RunConfig): Promise<"started" | "busy"> => {
    try {
      await request("/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(config),
      });
      return "started";
    } catch (error) {
      if (error instanceof ApiError && error.status === 409) return "busy";
      throw error;
    }
  },

  cancelRun: async (): Promise<void> => {
    await request("/run/cancel", { method: "POST" });
  },

  resetResults: async (): Promise<void> => {
    await request("/results", { method: "DELETE" });
  },
};
