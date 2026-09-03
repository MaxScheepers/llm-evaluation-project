const BASE = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export interface ModelRow {
  model_id: string;
  name: string;
  type: "local" | "cloud";
  correctness: number;
  latency_ms: number;
  consistency_std: number;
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
    run_index: number;
    model_answer: string;
    correctness_score: number;
    latency_ms: number;
    cost_per_query: number;
  }[];
}

export interface Run {
  id: number;
  status: "running" | "completed" | "failed";
  started_at: string;
  finished_at: string | null;
}

export interface RunConfig {
  repetitions: number;
  tasks_per_category: number;
}

export const api = {
  leaderboard: (): Promise<ModelRow[]> =>
    fetch(`${BASE}/results`).then((r) => r.json()),

  modelDetail: (id: string): Promise<ModelDetail> =>
    fetch(`${BASE}/results/${encodeURIComponent(id)}`).then((r) => r.json()),

  triggerRun: (config: RunConfig): Promise<Response> =>
    fetch(`${BASE}/run`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(config),
    }),

  cancelRun: (): Promise<Response> =>
    fetch(`${BASE}/run/cancel`, { method: "POST" }),

  resetResults: (): Promise<Response> =>
    fetch(`${BASE}/results`, { method: "DELETE" }),

  runs: (): Promise<Run[]> =>
    fetch(`${BASE}/runs`).then((r) => r.json()),
};
