"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { use } from "react";
import { api, ModelDetail } from "@/lib/api";
import ModelRadar from "@/components/ModelRadar";

interface AggregatedTask {
  task_id: string;
  category: string;
  prompt: string;
  avg_correctness: number;
  avg_latency_ms: number;
}

function aggregateTasks(detail: ModelDetail): AggregatedTask[] {
  const map = new Map<string, { sum_c: number; sum_l: number; count: number; category: string; prompt: string }>();
  for (const r of detail.task_results) {
    const existing = map.get(r.task_id);
    if (existing) {
      existing.sum_c += r.correctness_score;
      existing.sum_l += r.latency_ms;
      existing.count += 1;
    } else {
      map.set(r.task_id, { sum_c: r.correctness_score, sum_l: r.latency_ms, count: 1, category: r.category, prompt: r.prompt });
    }
  }
  return Array.from(map.entries()).map(([task_id, v]) => ({
    task_id,
    category: v.category,
    prompt: v.prompt,
    avg_correctness: v.sum_c / v.count,
    avg_latency_ms: v.sum_l / v.count,
  }));
}

export default function ModelDetailPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = use(params);
  const modelId = decodeURIComponent(id);

  const [detail, setDetail] = useState<ModelDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.modelDetail(modelId)
      .then(setDetail)
      .catch(() => setError("Could not load model details."))
      .finally(() => setLoading(false));
  }, [modelId]);

  if (loading) return <p className="text-gray-500 text-sm">Loading…</p>;
  if (error) return <p className="text-red-400 text-sm">{error}</p>;
  if (!detail) return null;

  const tasks = aggregateTasks(detail);

  return (
    <div className="space-y-6">
      <div className="flex items-center gap-4">
        <Link href="/" className="text-sm text-gray-400 hover:text-gray-200 transition-colors">
          ← Leaderboard
        </Link>
        <h2 className="text-2xl font-bold">{modelId}</h2>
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
                  {t.avg_correctness.toFixed(2)}
                </td>
                <td className="px-4 py-3 text-right text-gray-300">
                  {t.avg_latency_ms.toFixed(0)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
