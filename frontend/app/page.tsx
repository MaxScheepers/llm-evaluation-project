"use client";

import { Suspense, useCallback, useEffect, useRef, useState } from "react";
import { api, ModelRow, Run } from "@/lib/api";
import { useView } from "@/lib/useView";
import ViewControls from "@/components/ViewControls";
import LeaderboardChart from "@/components/LeaderboardChart";
import LeaderboardTable from "@/components/LeaderboardTable";
import RunButton from "@/components/RunButton";

const plural = (n: number) => `${n} rep${n === 1 ? "" : "s"}`;

/** One line under the controls: which data the table is built from. */
function describeView(view: ReturnType<typeof useView>[0], runs: Run[]): string {
  if (view.dataset === null) {
    return view.scope === "last"
      ? "Allrounder: the last run of every dataset, datasets weighted equally"
      : "Allrounder: all runs of every dataset, datasets weighted equally";
  }
  const ofDataset = runs.filter((r) => r.dataset === view.dataset);
  if (view.run !== null) {
    const run = ofDataset.find((r) => r.id === view.run);
    return run ? `Run #${run.id} · ${plural(run.repetitions)} · ${run.status}` : `Run #${view.run}`;
  }
  if (view.scope === "last") {
    const last = ofDataset.find((r) => r.status === "completed");
    return last ? `Run #${last.id} · ${plural(last.repetitions)}` : "No completed run yet";
  }
  return "All runs of this dataset combined";
}

function Leaderboard() {
  const [view] = useView();
  const [data, setData] = useState<ModelRow[]>([]);
  const [runs, setRuns] = useState<Run[]>([]);
  const [isRunning, setIsRunning] = useState(false);
  const [loading, setLoading] = useState(true);
  const [refreshKey, setRefreshKey] = useState(0);
  // Only the newest request may write the state: a slow answer for an earlier view must not win.
  const latestRequest = useRef(0);

  const fetchLeaderboard = useCallback(async () => {
    const request = ++latestRequest.current;
    try {
      const [rows, runList] = await Promise.all([api.leaderboard(view), api.runs()]);
      if (request !== latestRequest.current) return;
      setData(rows);
      setRuns(runList);
    } catch {
      // backend not reachable yet, or the view names something that does not exist
      if (request === latestRequest.current) setData([]);
    } finally {
      if (request === latestRequest.current) setLoading(false);
    }
    // view is an object rebuilt on every render; its fields are the real inputs
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [view.dataset, view.scope, view.run]);

  useEffect(() => {
    fetchLeaderboard();
  }, [fetchLeaderboard]);

  const handleReset = async () => {
    if (!window.confirm("Delete all results and runs? This cannot be undone.")) return;
    await api.resetResults();
    setData([]);
    setRuns([]);
    setRefreshKey((k) => k + 1);
  };

  return (
    <div className="space-y-6">
      <div className="flex items-start justify-between gap-6">
        <div>
          <h2 className="text-2xl font-bold">Leaderboard</h2>
          <p className="text-sm text-gray-400 mt-1">
            Models ranked by overall score, which is the correctness (0–5). Models that cannot
            be told apart share a rank (e.g. 2=). Consistency and latency are shown for
            reference only.
          </p>
          <div className="mt-3 space-y-2">
            <ViewControls refreshKey={refreshKey} />
            <p className="text-xs text-gray-500">{describeView(view, runs)}</p>
          </div>
        </div>
        <RunButton
          onRunStart={() => setIsRunning(true)}
          onRunComplete={() => {
            setIsRunning(false);
            setRefreshKey((k) => k + 1);
            fetchLeaderboard();
          }}
        />
      </div>

      {loading ? (
        <p className="text-gray-500 text-sm">Loading…</p>
      ) : (
        <>
          {data.length > 0 && <LeaderboardChart data={data} />}
          <LeaderboardTable data={data} view={view} isRunning={isRunning} onReset={handleReset} />
        </>
      )}
    </div>
  );
}

// useSearchParams needs a Suspense boundary for static rendering.
export default function LeaderboardPage() {
  return (
    <Suspense fallback={<p className="text-gray-500 text-sm">Loading…</p>}>
      <Leaderboard />
    </Suspense>
  );
}
