"use client";

import { Suspense, useCallback, useEffect, useRef, useState } from "react";
import { api, errorText, ExcludedResults, ModelRow, Run } from "@/lib/api";
import { useView } from "@/lib/useView";
import ViewControls from "@/components/ViewControls";
import LeaderboardChart from "@/components/LeaderboardChart";
import ScoreHeatmap from "@/components/ScoreHeatmap";
import LeaderboardTable from "@/components/LeaderboardTable";
import RunButton from "@/components/RunButton";
import { LoadError } from "@/components/ui";

const plural = (n: number) => `${n} rep${n === 1 ? "" : "s"}`;

/** One line under the controls: which data the table is built from. */
function describeView(view: ReturnType<typeof useView>[0], runs: Run[]): string {
  if (view.dataset === null) {
    if (view.scope === "all") return "All datasets: every run of every dataset, each dataset weighted equally";
    const last = runs.find((r) => r.comparable); // the run list is newest first
    return last ? `Run #${last.id} · ${last.dataset} · ${plural(last.repetitions)}` : "No comparable run yet";
  }
  const ofDataset = runs.filter((r) => r.dataset === view.dataset);
  if (view.run !== null) {
    const run = ofDataset.find((r) => r.id === view.run);
    return run
      ? `Run #${run.id} · ${plural(run.repetitions)} · ${run.status}`
      : `Run #${view.run} was not found in dataset ${view.dataset}`;
  }
  return "All runs of this dataset combined";
}

/** Says what "Last Run" / "All Datasets" left out, or null if nothing. */
function describeExcluded(excluded: ExcludedResults | null): string | null {
  if (!excluded) return null;
  const { task_changed, judge_changed } = excluded;
  const total = task_changed + judge_changed;
  if (total === 0) return null;
  const reasons = [
    task_changed > 0 && `${task_changed} for tasks that were edited or removed since`,
    judge_changed > 0 && `${judge_changed} scored with another judge model or prompt`,
  ].filter(Boolean);
  return `Not counted: ${total} result${total === 1 ? "" : "s"} (${reasons.join(", ")}). Single Run still shows them.`;
}

/**
 * Text for an empty table. "Last Run" and "All Datasets" only count runs scored with the current
 * formulas, so after a scoring change older runs vanish from them; say so instead of
 * suggesting there is no data at all.
 */
function emptyMessage(view: ReturnType<typeof useView>[0], runs: Run[], excludedCount: number): string {
  if (view.run !== null) {
    const found = runs.some((r) => r.id === view.run && r.dataset === view.dataset);
    return found ? "This run has no results." : "There is no such run. Pick another one above.";
  }
  const inView = view.dataset === null ? runs : runs.filter((r) => r.dataset === view.dataset);
  if (excludedCount > 0) {
    return "No result in this view can be counted. See the note above the table.";
  }
  if (inView.some((r) => r.comparable)) {
    return "The comparable runs in this view have no valid results.";
  }
  const hidden = inView.filter((r) => r.status === "completed" && !r.comparable).length;
  if (hidden === 0) {
    return "No results yet. Run an evaluation to get started.";
  }
  const one = hidden === 1;
  return (
    `No comparable runs yet. ${hidden} completed run${one ? " was" : "s were"} scored with ` +
    `an older version of the scoring formulas and ${one ? "is" : "are"} not mixed into these ` +
    "statistics. Start a new run, or open an old one under Single Run."
  );
}

function Leaderboard() {
  const [view] = useView();
  const [data, setData] = useState<ModelRow[]>([]);
  const [runs, setRuns] = useState<Run[]>([]);
  const [excluded, setExcluded] = useState<ExcludedResults | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [loading, setLoading] = useState(true);
  // loadError replaces the table: an empty table would claim there are no results.
  const [loadError, setLoadError] = useState<string | null>(null);
  const [resetError, setResetError] = useState<string | null>(null);
  const [refreshKey, setRefreshKey] = useState(0);
  // Only the newest request may write the state: a slow answer for an earlier view must not win.
  const latestRequest = useRef(0);

  const fetchLeaderboard = useCallback(async () => {
    const request = ++latestRequest.current;
    try {
      const [rows, runList, left] = await Promise.all([
        api.leaderboard(view),
        api.runs(),
        // A single run leaves nothing out.
        view.run === null ? api.excludedResults(view) : null,
      ]);
      if (request !== latestRequest.current) return;
      setData(rows);
      setExcluded(left);
      setRuns(runList);
      setLoadError(null);
    } catch (e) {
      // backend not reachable, or the view names something that does not exist
      if (request !== latestRequest.current) return;
      setData([]);
      setExcluded(null);
      setLoadError(errorText(e));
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
    setResetError(null);
    try {
      await api.resetResults();
    } catch (e) {
      setResetError(`Reset failed: ${errorText(e)}`);
      return;
    }
    setData([]);
    setRuns([]);
    setExcluded(null);
    setRefreshKey((k) => k + 1);
  };

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold">Leaderboard</h2>
        <p className="text-sm text-gray-400 mt-1">
          Models ranked by quality score (0–5), the average of the category scores on the tasks
          all ranked models have. Models that cannot be told apart share a rank (e.g. 2=).
          Cost, latency and consistency are shown for reference only.
        </p>
        <div className="mt-3 space-y-2">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <ViewControls refreshKey={refreshKey} />
            <RunButton
              onRunStart={() => setIsRunning(true)}
              onRunEnd={() => {
                setIsRunning(false);
                setRefreshKey((k) => k + 1);
                fetchLeaderboard();
              }}
            />
          </div>
          {/* Not while loading: without the run list the line would claim there is no run. */}
          {!loading && !loadError && <p className="text-xs text-gray-500">{describeView(view, runs)}</p>}
          {!loading && !loadError && describeExcluded(excluded) && (
            <p className="text-xs text-amber-400">{describeExcluded(excluded)}</p>
          )}
        </div>
      </div>

      {resetError && (
        <p role="alert" className="text-sm text-red-400">
          {resetError}
        </p>
      )}

      {loading ? (
        <p className="text-gray-500 text-sm">Loading…</p>
      ) : loadError ? (
        <LoadError message={loadError} />
      ) : (
        <>
          <LeaderboardTable
            data={data}
            view={view}
            isRunning={isRunning}
            onReset={handleReset}
            emptyMessage={emptyMessage(view, runs, excluded ? excluded.task_changed + excluded.judge_changed : 0)}
          />
          {data.length > 0 && <LeaderboardChart data={data} />}
          <ScoreHeatmap data={data} byDataset={view.dataset === null && view.scope === "all"} />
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
