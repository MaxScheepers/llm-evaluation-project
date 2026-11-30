"use client";

import { useEffect, useState } from "react";
import { api, Dataset, Run } from "@/lib/api";
import { useView } from "@/lib/useView";
import ScopeToggle from "@/components/ScopeToggle";

const SELECT =
  "rounded-md border border-gray-700 bg-gray-900 px-2 py-1 text-xs text-gray-200 focus:outline-none focus:border-indigo-500";

export function runLabel(run: Run, withDataset = false): string {
  const date = run.started_at.slice(0, 16).replace("T", " ");
  const state = run.status === "completed" ? "" : ` · ${run.status}`;
  const dataset = withDataset ? ` · ${run.dataset}` : "";
  return `#${run.id}${dataset} · ${date} · ${run.repetitions} rep${run.repetitions === 1 ? "" : "s"}${state}`;
}

/**
 * Dataset, scope and single-run selection. The state lives in the URL (see useView),
 * so the leaderboard and the model pages share it.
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

  // With a dataset chosen, only its runs. Without one, every run: picking a run then
  // also switches to the dataset it belongs to (a run has exactly one dataset).
  const selectableRuns = view.dataset === null ? runs : runs.filter((r) => r.dataset === view.dataset);

  return (
    <div className="flex flex-wrap items-center gap-3">
      <label className="flex items-center gap-2 text-xs text-gray-500">
        Dataset
        <select
          className={SELECT}
          value={view.dataset ?? ""}
          onChange={(e) => setView({ dataset: e.target.value === "" ? null : e.target.value })}
        >
          <option value="">All datasets (allrounder)</option>
          {datasets.map((d) => (
            <option key={d.name} value={d.name}>
              {d.name}
            </option>
          ))}
          {/* The URL can name a dataset that does not exist (typo, file removed): show it. */}
          {view.dataset !== null && datasets.length > 0 && !datasets.some((d) => d.name === view.dataset) && (
            <option value={view.dataset}>{view.dataset} (unknown)</option>
          )}
        </select>
      </label>

      <ScopeToggle
        mode={view.run === null ? view.scope : "single"}
        singleDisabled={selectableRuns.length === 0}
        onChange={(mode) => {
          if (mode !== "single") {
            setView({ scope: mode });
            return;
          }
          if (view.run !== null) return;
          // Single run starts on the newest run of the chosen dataset (or of all datasets in
          // the allrounder, which then switches to that run's dataset); the dropdown picks
          // another one. A dataset without runs keeps the tab disabled.
          const newest = selectableRuns[0];
          if (newest) setView({ dataset: newest.dataset, run: newest.id });
        }}
      />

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
          {selectableRuns.map((r) => (
            <option key={r.id} value={r.id}>
              {runLabel(r, view.dataset === null)}
            </option>
          ))}
          {/* The URL can name a run that is not in the list (deleted): keep it selectable. */}
          {!selectableRuns.some((r) => r.id === view.run) && <option value={view.run}>#{view.run}</option>}
        </select>
      )}
    </div>
  );
}
