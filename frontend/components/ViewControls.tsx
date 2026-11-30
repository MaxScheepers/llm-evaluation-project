"use client";

import { useEffect, useState } from "react";
import { api, Dataset, Run } from "@/lib/api";
import { useView } from "@/lib/useView";
import ScopeToggle, { ViewMode } from "@/components/ScopeToggle";

const SELECT =
  "max-w-full rounded-md border border-gray-700 bg-gray-900 px-2 py-1 text-xs text-gray-200 focus:outline-none focus:border-indigo-500";

export function runLabel(run: Run): string {
  const date = run.started_at.slice(0, 16).replace("T", " ");
  return `#${run.id} · ${date} · ${run.dataset}`;
}

/**
 * View selection: last run, all runs, a single run or a dataset. Only the last two need a
 * dropdown. The state lives in the URL (see useView), so the leaderboard and the model
 * pages share it.
 */
export default function ViewControls({ refreshKey = 0 }: { refreshKey?: number }) {
  const [view, setView] = useView();
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [runs, setRuns] = useState<Run[]>([]);

  // refreshKey: reload the run list after a new run finished.
  useEffect(() => {
    api.datasets().then(setDatasets).catch(() => setDatasets([]));
    api.runs().then(setRuns).catch(() => setRuns([]));
  }, [refreshKey]);

  const mode: ViewMode = view.run !== null ? "single" : view.dataset !== null ? "dataset" : view.scope;

  const changeMode = (next: ViewMode) => {
    if (next === mode) return;
    if (next === "last" || next === "all") {
      setView({ dataset: null, scope: next });
    } else if (next === "dataset") {
      // Coming from a single run, stay on its dataset.
      const dataset = view.dataset ?? datasets[0]?.name;
      if (dataset !== undefined) setView({ dataset, scope: "all" });
    } else {
      // Single run starts on the newest run; a run has exactly one dataset. From the
      // dataset view, prefer the newest run of the chosen dataset.
      const newest = runs.find((r) => r.dataset === view.dataset) ?? runs[0];
      if (newest) setView({ dataset: newest.dataset, run: newest.id });
    }
  };

  return (
    <div className="flex flex-wrap items-center gap-3">
      <ScopeToggle
        mode={mode}
        singleDisabled={runs.length === 0}
        datasetDisabled={datasets.length === 0}
        onChange={changeMode}
      />

      {mode === "dataset" && (
        <select
          aria-label="Dataset"
          className={SELECT}
          value={view.dataset ?? ""}
          onChange={(e) => setView({ dataset: e.target.value, scope: "all" })}
        >
          {datasets.map((d) => (
            <option key={d.name} value={d.name}>
              {d.name}
            </option>
          ))}
          {/* The URL can name a dataset that does not exist (typo, file removed): show it. */}
          {datasets.length > 0 && !datasets.some((d) => d.name === view.dataset) && (
            <option value={view.dataset ?? ""}>{view.dataset} (unknown)</option>
          )}
        </select>
      )}

      {view.run !== null && (
        <select
          aria-label="Single run"
          className={SELECT}
          value={view.run}
          onChange={(e) => {
            const run = runs.find((r) => r.id === Number(e.target.value));
            if (run) setView({ dataset: run.dataset, run: run.id });
          }}
        >
          {runs.map((r) => (
            <option key={r.id} value={r.id}>
              {runLabel(r)}
            </option>
          ))}
          {/* The URL can name a run that is not in the list (deleted): keep it selectable. */}
          {!runs.some((r) => r.id === view.run) && <option value={view.run}>#{view.run}</option>}
        </select>
      )}
    </div>
  );
}
