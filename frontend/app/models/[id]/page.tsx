"use client";

import { Suspense, useEffect, useState } from "react";
import Link from "next/link";
import { use } from "react";
import { api, ModelDetail } from "@/lib/api";
import { useScope } from "@/lib/useScope";
import ScopeToggle from "@/components/ScopeToggle";
import ModelRadar from "@/components/ModelRadar";

interface AggregatedTask {
  task_id: string;
  category: string;
  prompt: string;
  /** null when no result of this task is valid (status "ok"). */
  avg_correctness: number | null;
  avg_latency_ms: number | null;
  n_valid: number;
  n_total: number;
}

// Only rows with status "ok" enter the averages. Failed rows have null values and
// must not be counted as zeros.
function aggregateTasks(detail: ModelDetail): AggregatedTask[] {
  const map = new Map<string, { sum_c: number; sum_l: number; valid: number; total: number; category: string; prompt: string }>();
  for (const r of detail.task_results) {
    const entry = map.get(r.task_id) ?? { sum_c: 0, sum_l: 0, valid: 0, total: 0, category: r.category, prompt: r.prompt };
    entry.total += 1;
    if (r.status === "ok" && r.correctness_score !== null && r.latency_ms !== null) {
      entry.sum_c += r.correctness_score;
      entry.sum_l += r.latency_ms;
      entry.valid += 1;
    }
    map.set(r.task_id, entry);
  }
  return Array.from(map.entries()).map(([task_id, v]) => ({
    task_id,
    category: v.category,
    prompt: v.prompt,
    avg_correctness: v.valid > 0 ? v.sum_c / v.valid : null,
    avg_latency_ms: v.valid > 0 ? v.sum_l / v.valid : null,
    n_valid: v.valid,
    n_total: v.total,
  }));
}

function ModelDetailView({ modelId }: { modelId: string }) {
  const [scope, setScope] = useScope();

  const [detail, setDetail] = useState<ModelDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.modelDetail(modelId, scope)
      .then((d) => {
        setDetail(d);
        setError(null);
      })
      .catch(() => setError("Could not load model details."))
      .finally(() => setLoading(false));
  }, [modelId, scope]);

  if (loading) return <p className="text-gray-500 text-sm">Loading…</p>;
  if (error) return <p className="text-red-400 text-sm">{error}</p>;
  if (!detail) return null;

  const tasks = aggregateTasks(detail);

  return (
    <div className="space-y-6">
      <div className="flex items-center gap-4">
        <Link href={`/?scope=${scope}`} className="text-sm text-gray-400 hover:text-gray-200 transition-colors">
          ← Leaderboard
        </Link>
        <h2 className="text-2xl font-bold">{modelId}</h2>
        <ScopeToggle scope={scope} onChange={setScope} />
      </div>

      {detail.category_scores.length > 0 && (
        <ModelRadar scores={detail.category_scores} />
      )}

      <div className="rounded-lg border border-gray-800 bg-gray-900 overflow-hidden">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b border-gray-800 text-gray-400 text-xs uppercase tracking-wider">
              <th className="px-4 py-3 text-left">Task</th>
              <th className="px-4 py-3 text-left">Category</th>
              <th className="px-4 py-3 text-left">Prompt</th>
              <th className="px-4 py-3 text-right">Avg Score</th>
              <th className="px-4 py-3 text-right">Avg Latency (ms)</th>
              <th className="px-4 py-3 text-right" title="Valid results / all results of this task">Valid</th>
            </tr>
          </thead>
          <tbody>
            {tasks.map((t) => (
              <tr key={t.task_id} className="border-b border-gray-800 last:border-0 hover:bg-gray-800/50 transition-colors">
                <td className="px-4 py-3 font-mono text-xs text-gray-400">{t.task_id}</td>
                <td className="px-4 py-3">
                  <span className="rounded-full px-2 py-0.5 text-xs bg-gray-800 text-gray-300">
                    {t.category}
                  </span>
                </td>
                <td className="px-4 py-3 text-gray-300 max-w-xs truncate" title={t.prompt}>
                  {t.prompt}
                </td>
                <td className="px-4 py-3 text-right font-medium text-indigo-300">
                  {t.avg_correctness === null ? "–" : t.avg_correctness.toFixed(2)}
                </td>
                <td className="px-4 py-3 text-right text-gray-300">
                  {t.avg_latency_ms === null ? "–" : t.avg_latency_ms.toFixed(0)}
                </td>
                <td className="px-4 py-3 text-right text-gray-400">
                  {t.n_valid}/{t.n_total}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export default function ModelDetailPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = use(params);
  const modelId = decodeURIComponent(id);
  return (
    <Suspense fallback={<p className="text-gray-500 text-sm">Loading…</p>}>
      <ModelDetailView modelId={modelId} />
    </Suspense>
  );
}
