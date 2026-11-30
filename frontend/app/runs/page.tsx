"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { api, Run } from "@/lib/api";

function duration(run: Run): string {
  if (!run.finished_at) return "–";
  const seconds = Math.round((Date.parse(run.finished_at) - Date.parse(run.started_at)) / 1000);
  if (Number.isNaN(seconds)) return "–";
  return seconds >= 60 ? `${Math.floor(seconds / 60)} min ${seconds % 60} s` : `${seconds} s`;
}

const STATUS_STYLE: Record<Run["status"], string> = {
  completed: "bg-emerald-900/50 text-emerald-400",
  running: "bg-indigo-900/50 text-indigo-300",
  failed: "bg-red-900/50 text-red-400",
};

export default function RunsPage() {
  const [runs, setRuns] = useState<Run[] | null>(null);
  const [error, setError] = useState(false);

  useEffect(() => {
    api.runs().then(setRuns).catch(() => setError(true));
  }, []);

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold">Runs</h2>
        <p className="text-sm text-gray-400 mt-1">
          Every evaluation run with its settings. Open one to read every answer and judge verdict.
        </p>
      </div>
      {error && <p className="text-sm text-red-400">Could not load the runs.</p>}
      {runs === null && !error && <p className="text-sm text-gray-500">Loading…</p>}
      {runs && (
        <div className="rounded-lg border border-gray-800 bg-gray-900 overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-gray-800 text-gray-400 text-xs uppercase tracking-wider">
                <th className="px-4 py-3 text-left">Run</th>
                <th className="px-4 py-3 text-left">Dataset</th>
                <th className="px-4 py-3 text-left">Started</th>
                <th className="px-4 py-3 text-right">Duration</th>
                <th className="px-4 py-3 text-right">Reps</th>
                <th className="px-4 py-3 text-right" title="Tasks per category">Tasks/cat.</th>
                <th className="px-4 py-3 text-left">Judge</th>
                <th className="px-4 py-3 text-left">Status</th>
                <th className="px-4 py-3 text-right">Leaderboard</th>
              </tr>
            </thead>
            <tbody>
              {runs.length === 0 && (
                <tr><td colSpan={9} className="px-4 py-8 text-center text-gray-500">No runs yet.</td></tr>
              )}
              {runs.map((r) => (
                <tr key={r.id} className="border-b border-gray-800 last:border-0 hover:bg-gray-800/50 transition-colors">
                  <td className="px-4 py-3">
                    <Link href={`/runs/${r.id}`} className="text-indigo-400 hover:text-indigo-300 underline underline-offset-2">
                      #{r.id}
                    </Link>
                  </td>
                  <td className="px-4 py-3 text-gray-300">{r.dataset}</td>
                  <td className="px-4 py-3 text-gray-400">{r.started_at}</td>
                  <td className="px-4 py-3 text-right text-gray-400">{duration(r)}</td>
                  <td className="px-4 py-3 text-right text-gray-300">{r.repetitions}</td>
                  <td className="px-4 py-3 text-right text-gray-300">{r.tasks_per_category ?? "all"}</td>
                  <td className="px-4 py-3 text-gray-400">{r.judge_model ?? "–"}</td>
                  <td className="px-4 py-3">
                    <span className={`rounded-full px-2 py-0.5 text-xs ${STATUS_STYLE[r.status]}`}>{r.status}</span>
                  </td>
                  <td className="px-4 py-3 text-right">
                    <Link
                      href={`/?dataset=${encodeURIComponent(r.dataset)}&run=${r.id}`}
                      className="text-gray-400 hover:text-gray-200"
                    >
                      view →
                    </Link>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
