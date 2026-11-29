"use client";

import Link from "next/link";
import { ModelRow, View, viewQuery } from "@/lib/api";

interface Props {
  data: ModelRow[];
  view: View;
  isRunning: boolean;
  onReset: () => void;
}

const UNRANKED_HINT =
  "fewer than 90% of their answers are valid (judge errors excluded), or (allrounder) a " +
  "dataset is missing. Their average would only cover the tasks that worked.";

function fmt(n: number | null, decimals = 2) {
  return n === null ? "–" : n.toFixed(decimals);
}

export default function LeaderboardTable({ data, view, isRunning, onReset }: Props) {
  const allrounder = view.dataset === null;
  const hasUnranked = data.some((row) => !row.ranked);
  return (
    <div className="rounded-lg border border-gray-800 bg-gray-900 overflow-hidden">
      <div className="flex items-center justify-between px-4 py-3 border-b border-gray-800">
        <span className="text-xs uppercase tracking-wider text-gray-400">Results</span>
        {data.length > 0 && !isRunning && (
          <button
            onClick={onReset}
            className="text-xs text-gray-500 hover:text-red-400 transition-colors"
          >
            Reset
          </button>
        )}
      </div>
      {isRunning && (
        <div className="bg-indigo-900/40 border-b border-indigo-700 px-4 py-2 text-sm text-indigo-300">
          Evaluation running — results will refresh automatically when complete.
        </div>
      )}
      <table className="w-full text-sm">
        <thead>
          <tr className="border-b border-gray-800 text-gray-400 text-xs uppercase tracking-wider">
            <th className="px-4 py-3 text-left">#</th>
            <th className="px-4 py-3 text-left">Model</th>
            <th className="px-4 py-3 text-left">Type</th>
            <th className="px-4 py-3 text-right">Correctness</th>
            <th className="px-4 py-3 text-right">Latency (ms)</th>
            <th className="px-4 py-3 text-right" title="Std of the score across repetitions (needs 3+). A determinism check, not part of the overall score.">Consistency σ</th>
            <th className="px-4 py-3 text-right" title="Valid results / all results. Only valid results enter the statistics.">Valid</th>
            {allrounder && <th className="px-4 py-3 text-right" title="Datasets the average covers">Datasets</th>}
            <th className="px-4 py-3 text-right">Overall</th>
          </tr>
        </thead>
        <tbody>
          {data.length === 0 && (
            <tr>
              <td colSpan={allrounder ? 9 : 8} className="px-4 py-8 text-center text-gray-500">
                No results yet. Run an evaluation to get started.
              </td>
            </tr>
          )}
          {data.map((row, i) => (
            <tr
              key={row.model_id}
              className={`border-b border-gray-800 last:border-0 hover:bg-gray-800/50 transition-colors ${
                row.ranked ? "" : "opacity-50"
              }`}
              title={row.ranked ? undefined : UNRANKED_HINT}
            >
              {/* Ranked rows come first (backend order), so i + 1 is the rank. */}
              <td className="px-4 py-3 text-gray-500">{row.ranked ? i + 1 : "–"}</td>
              <td className="px-4 py-3">
                <Link
                  href={`/models/${encodeURIComponent(row.model_id)}?${viewQuery(view)}`}
                  className="text-indigo-400 hover:text-indigo-300 underline underline-offset-2"
                >
                  {row.name}
                </Link>
              </td>
              <td className="px-4 py-3">
                <span
                  className={`rounded-full px-2 py-0.5 text-xs font-medium ${
                    row.type === "local"
                      ? "bg-emerald-900/50 text-emerald-400"
                      : "bg-sky-900/50 text-sky-400"
                  }`}
                >
                  {row.type}
                </span>
              </td>
              <td className="px-4 py-3 text-right">{fmt(row.correctness)}</td>
              <td className="px-4 py-3 text-right">{fmt(row.latency_ms, 0)}</td>
              <td className="px-4 py-3 text-right">
                {fmt(row.consistency_std)}
              </td>
              <td className="px-4 py-3 text-right text-gray-400">
                {row.n_valid}/{row.n_total}
              </td>
              {allrounder && (
                <td className="px-4 py-3 text-right text-gray-400">
                  {row.n_datasets}/{row.n_datasets_total}
                </td>
              )}
              <td className="px-4 py-3 text-right font-semibold text-indigo-300">
                {fmt(row.overall_score)}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      {hasUnranked && (
        <p className="border-t border-gray-800 px-4 py-2 text-xs text-gray-500">
          Greyed-out models are not ranked: {UNRANKED_HINT}
        </p>
      )}
    </div>
  );
}
