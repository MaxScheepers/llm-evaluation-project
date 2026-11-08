const BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

/** "last" = latest completed run only, "all" = every run together. */
export type Scope = "last" | "all";

export interface ModelRow {
  model_id: string;
  name: string;
  type: "local" | "cloud";
  correctness: number;
  latency_ms: number;
  /** null when no run with >= 3 repetitions has a task with >= 2 valid repetitions. */
  consistency_std: number | null;
  n_consistency_tasks: number;
  /** false when consistency was left out of overall_score (weights scaled to 100%). */
  consistency_in_score: boolean;
  /** Valid (status "ok") and total result rows. Only valid rows enter the statistics. */
  n_valid: number;
  n_total: number;
  overall_score: number;
}

export interface ModelDetail {
  model_id: string;
  category_scores: { category: string; avg_score: number }[];
  task_results: {
    task_id: string;
    category: string;
    prompt: string;
    reference_answer: string;
    run_id: number;
    run_index: number;
    model_answer: string | null;
    /** null for rows that failed (status is not "ok"). */
    correctness_score: number | null;
    latency_ms: number | null;
    status: "ok" | "error" | "judge_error";
    error_message: string | null;
    /** llm_judge tasks only: the three criteria (1-5), reasoning, judge model and raw output. */
    judge_correctness: number | null;
    judge_completeness: number | null;
    judge_clarity: number | null;
    judge_reasoning: string | null;
    judge_model: string | null;
    judge_raw: string | null;
    /** true when the task was edited after this result was made. */
    task_changed: boolean;
  }[];
}

export interface Run {
  id: number;
  status: "running" | "completed" | "failed";
  started_at: string;
  finished_at: string | null;
  repetitions: number;
  /** null = all tasks. */
  tasks_per_category: number | null;
  /** null = the run used no llm_judge task. */
  judge_model: string | null;
}

export interface RunConfig {
  repetitions: number;
  tasks_per_category: number;
}

export interface RunPlan {
  models: { model_id: string; provider: string; type: "local" | "cloud" }[];
  categories: string[];
  tasks: number;
  repetitions: number;
  evaluations: number;
  judge_calls: number;
}

export const api = {
  leaderboard: (scope: Scope): Promise<ModelRow[]> =>
    fetch(`${BASE}/results?scope=${scope}`).then((r) => r.json()),

  modelDetail: (id: string, scope: Scope): Promise<ModelDetail> =>
    fetch(`${BASE}/results/${encodeURIComponent(id)}?scope=${scope}`).then((r) => {
      if (!r.ok) throw new Error(`model detail request failed: ${r.status}`);
      return r.json();
    }),

  triggerRun: (config: RunConfig): Promise<Response> =>
    fetch(`${BASE}/run`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(config),
    }),

  runPlan: (config: RunConfig): Promise<RunPlan> =>
    fetch(
      `${BASE}/run/plan?repetitions=${config.repetitions}&tasks_per_category=${config.tasks_per_category}`,
    ).then((r) => {
      if (!r.ok) throw new Error(`plan request failed: ${r.status}`);
      return r.json();
    }),

  cancelRun: (): Promise<Response> =>
    fetch(`${BASE}/run/cancel`, { method: "POST" }),

  resetResults: (): Promise<Response> =>
    fetch(`${BASE}/results`, { method: "DELETE" }),

  runs: (): Promise<Run[]> =>
    fetch(`${BASE}/runs`).then((r) => r.json()),
};
