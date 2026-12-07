"use client";

import Link from "next/link";
import { ModelRow, View, viewQuery } from "@/lib/api";
import { fmt, fmtPercent, fmtUsd } from "@/lib/format";

interface Props {
  data: ModelRow[];
  view: View;
  isRunning: boolean;
  onReset: () => void;
  /** Shown in the empty table; the page knows why it is empty. */
  emptyMessage?: string;
}

const UNRANKED_HINT =
  "fewer than 90% of their answers are valid (judge errors excluded), or (allrounder) a " +
  "dataset is missing. Their average would only cover the tasks that worked.";

const CI_NOTE =
  "95% range for the mean if other, similar tasks of the same categories had been asked; " +
  "variation from the judge, prompt wording and model randomness is not included.";

const RANK_NOTE =
  "A model's rank is 1 + the number of models that are clearly better on the shared tasks " +
  "(paired permutation test, p < 0.05, each pair on its own without correction for multiple " +
  "comparisons). Equal ranks (e.g. 2=) cannot be told apart. Ranges and ranks use different " +
  "methods, so they need not agree.";

const FORMAT_NOTE =
  "Factual, reasoning and classification tasks: share of answers in the requested format. " +
  "A right value in the wrong format scores 3 of 5.";

const COST_NOTE =
  "What the cloud provider charged, per 1000 tasks. Not part of the score; judge costs are " +
  "not included.";

const LOCAL_COST_HINT = "Local model: its cost cannot be determined generically.";

const TASKS_NOTE =
  "Tasks of this model with a valid result / all tasks of this view. The quality score and " +
  "the rank use only the tasks all ranked models have.";

const LATENCY_NOTE =
  "Median over the tasks (allrounder: mean of the dataset medians). Local and cloud values " +
  "are not comparable; local ones can include model loading. Not part of the score.";

const NO_ALLROUNDER_RANGE =
  "No range and no rank: fewer than 10 tasks or missing in some dataset.";

/** "2", or "2=" when another ranked model has the same rank (a tie); "–" without a rank. */
function rankLabel(row: ModelRow, data: ModelRow[]): string {
  if (!row.ranked || row.rank === null) return "–";
  const tied = data.some((other) => other !== row && other.ranked && other.rank === row.rank);
  return tied ? `${row.rank}=` : String(row.rank);
}

export default function LeaderboardTable({
  data,
  view,
  isRunning,
  onReset,
  emptyMessage = "No results yet. Run an evaluation to get started.",
}: Props) {
  // "Last Run" has no dataset either, but is a single run.
  const allrounder = view.dataset === null && view.scope === "all";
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
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b border-gray-800 text-gray-400 text-xs uppercase tracking-wider">
              <th className="px-4 py-3 text-left" title={RANK_NOTE}>#</th>
              <th className="px-4 py-3 text-left">Model</th>
              <th className="px-4 py-3 text-left">Type</th>
              <th className="px-4 py-3 text-right" title={CI_NOTE}>Quality score</th>
              <th className="px-4 py-3 text-right" title={FORMAT_NOTE}>Format</th>
              <th className="px-4 py-3 text-right" title={COST_NOTE}>$ / 1000 tasks</th>
              <th className="px-4 py-3 text-right" title={LATENCY_NOTE}>Median latency (ms)</th>
              <th className="px-4 py-3 text-right" title="Std of the score across repetitions (needs 3+). A determinism check, not part of the quality score.">Consistency σ</th>
              <th className="px-4 py-3 text-right" title={TASKS_NOTE}>Tasks</th>
              <th className="px-4 py-3 text-right" title="Valid results / all results. Only valid results enter the statistics.">Valid</th>
              {allrounder && <th className="px-4 py-3 text-right" title="Datasets the average covers">Datasets</th>}
            </tr>
          </thead>
          <tbody>
            {data.length === 0 && (
              <tr>
                <td colSpan={allrounder ? 11 : 10} className="px-4 py-8 text-center text-gray-500">
                  {emptyMessage}
                </td>
              </tr>
            )}
            {data.map((row) => (
              <tr
                key={row.model_id}
                className={`border-b border-gray-800 last:border-0 hover:bg-gray-800/50 transition-colors ${
                  row.ranked ? "" : "opacity-50"
                }`}
                title={row.ranked ? undefined : UNRANKED_HINT}
              >
                {/* The backend ranks with uncertainty: models it cannot tell apart share a rank. */}
                <td
                  className="px-4 py-3 text-gray-500"
                  title={allrounder && row.ranked && row.rank === null ? NO_ALLROUNDER_RANGE : undefined}
                >
                  {rankLabel(row, data)}
                </td>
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
                <td className="px-4 py-3 text-right font-semibold text-indigo-300 whitespace-nowrap">
                  {fmt(row.quality_score)}
                  {row.quality_score !== null && (
                    <span
                      className="ml-1 text-xs font-normal text-gray-500"
                      title={
                        row.ci_low !== null
                          ? CI_NOTE
                          : allrounder
                            ? NO_ALLROUNDER_RANGE
                            : "No range: fewer than 10 tasks."
                      }
                    >
                      {row.ci_low !== null && row.ci_high !== null
                        ? `[${row.ci_low.toFixed(2)}–${row.ci_high.toFixed(2)}]`
                        : allrounder
                          ? "no range"
                          : "n<10"}
                    </span>
                  )}
                </td>
                <td className="px-4 py-3 text-right">{fmtPercent(row.format_rate)}</td>
                <td className="px-4 py-3 text-right" title={row.type === "local" ? LOCAL_COST_HINT : undefined}>
                  {fmtUsd(row.cost_per_1000_usd)}
                </td>
                <td className="px-4 py-3 text-right">{fmt(row.latency_ms, 0)}</td>
                <td className="px-4 py-3 text-right">
                  {fmt(row.consistency_std)}
                </td>
                <td
                  className={`px-4 py-3 text-right ${row.shared_basis ? "text-gray-400" : "text-amber-400"}`}
                  title={
                    row.shared_basis
                      ? `Score uses ${row.n_tasks_scored} tasks.`
                      : "No task shared with all ranked models: this score covers other tasks."
                  }
                >
                  {row.n_tasks}/{row.n_tasks_board}
                </td>
                <td className="px-4 py-3 text-right text-gray-400">
                  {row.n_valid}/{row.n_total}
                </td>
                {allrounder && (
                  <td className="px-4 py-3 text-right text-gray-400">
                    {row.n_datasets}/{row.n_datasets_total}
                  </td>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {data.length > 0 && (
        <p className="border-t border-gray-800 px-4 py-2 text-xs text-gray-500">
          [low–high]: {CI_NOTE} {RANK_NOTE} $ / 1000 tasks: “–” for local models, whose cost cannot be
          determined generically.
        </p>
      )}
      {hasUnranked && (
        <p className="border-t border-gray-800 px-4 py-2 text-xs text-gray-500">
          Greyed-out models are not ranked: {UNRANKED_HINT}
        </p>
      )}
    </div>
  );
}
