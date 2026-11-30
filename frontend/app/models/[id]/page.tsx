"use client";

import { Fragment, Suspense, use } from "react";
import Link from "next/link";
import { api, ApiError, errorText, ModelDetail, viewQuery } from "@/lib/api";
import { fmt } from "@/lib/format";
import { useFetch } from "@/lib/useFetch";
import { useToggleSet } from "@/lib/useToggleSet";
import { LoadError, TEXT_BLOCK } from "@/components/ui";
import { useView } from "@/lib/useView";
import ViewControls from "@/components/ViewControls";
import ModelRadar from "@/components/ModelRadar";
import ModelSelect from "@/components/ModelSelect";
import TestCount from "@/components/TestCount";
import ResultCard, { STATUS_STYLE } from "@/components/ResultCard";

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
  const [view] = useView();

  const [open, toggle] = useToggleSet<string>();
  const { data: detail, error, loading } = useFetch(`${modelId}?${viewQuery(view)}`, () =>
    api.modelDetail(modelId, view),
  );
  // 404: the model has no results in this view, or the view names an unknown dataset.
  const noResults = error instanceof ApiError && error.status === 404;

  const tasks = detail ? aggregateTasks(detail) : [];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center gap-4">
        <Link href={`/?${viewQuery(view)}`} className="text-sm text-gray-400 hover:text-gray-200 transition-colors">
          ← Leaderboard
        </Link>
        <h2 className="text-2xl font-bold">Models</h2>
        <ModelSelect modelId={modelId} view={view} />
      </div>
      <ViewControls />

      {loading && <p className="text-gray-500 text-sm">Loading…</p>}
      {noResults && <p className="text-gray-400 text-sm">No results for this model in this view.</p>}
      {error !== null && !noResults && <LoadError message={errorText(error)} />}

      {detail && (
        <>
          {detail.category_scores.length > 0 && <ModelRadar scores={detail.category_scores} />}

          <div className="rounded-lg border border-gray-800 bg-gray-900 overflow-x-auto [container-type:inline-size]">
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
                {tasks.map((t) => {
                  const isOpen = open.has(t.task_id);
                  return (
                    <Fragment key={t.task_id}>
                      <tr
                        onClick={() => toggle(t.task_id)}
                        className="border-b border-gray-800 hover:bg-gray-800/50 transition-colors cursor-pointer"
                      >
                        <td className="px-4 py-3 font-mono text-xs text-gray-400">
                          <span className="mr-2 text-gray-600">{isOpen ? "▾" : "▸"}</span>
                          {t.task_id}
                        </td>
                        <td className="px-4 py-3">
                          <span className="rounded-full px-2 py-0.5 text-xs bg-gray-800 text-gray-300">{t.category}</span>
                        </td>
                        <td className="px-4 py-3 text-gray-300" title={t.prompt}>
                          <div className="w-48 truncate xl:w-72">{t.prompt}</div>
                        </td>
                        <td className="px-4 py-3 text-right font-medium text-indigo-300">
                          {fmt(t.avg_correctness)}
                          <TestCount results={detail.task_results.filter((r) => r.task_id === t.task_id)} />
                        </td>
                        <td className="px-4 py-3 text-right text-gray-300">
                          {fmt(t.avg_latency_ms, 0)}
                        </td>
                        <td className="px-4 py-3 text-right text-gray-400">{t.n_valid}/{t.n_total}</td>
                      </tr>
                      {isOpen && (
                        <tr className="border-b border-gray-800">
                          <td colSpan={6} className="p-0">
                            <div className="sticky left-0 w-[100cqw]">
                              <div className="px-4 py-3 bg-gray-900/60">
                                <p className="text-xs uppercase tracking-wider text-gray-500 mb-1">Prompt</p>
                                <pre className={TEXT_BLOCK}>{t.prompt}</pre>
                              </div>
                              {detail.task_results
                                .filter((r) => r.task_id === t.task_id)
                                .map((r) => (
                                  <div key={`${r.run_id}-${r.run_index}`} className="border-t border-gray-800">
                                    <div className="flex items-center gap-3 px-4 pt-3 text-xs text-gray-400">
                                      <span>Run #{r.run_id} · repetition {r.run_index + 1}</span>
                                      <span className={`rounded-full px-2 py-0.5 ${STATUS_STYLE[r.status]}`}>{r.status}</span>
                                    </div>
                                    <ResultCard r={r} showPrompt={false} />
                                  </div>
                                ))}
                            </div>
                          </td>
                        </tr>
                      )}
                    </Fragment>
                  );
                })}
              </tbody>
            </table>
          </div>
        </>
      )}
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
