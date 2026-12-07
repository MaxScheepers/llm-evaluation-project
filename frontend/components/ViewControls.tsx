"use client";

import { useEffect, useState } from "react";
import { api, Dataset, Run } from "@/lib/api";
import { useView } from "@/lib/useView";
import { formatDateTime } from "@/lib/format";
import ScopeToggle, { ViewMode } from "@/components/ScopeToggle";
import { SELECT } from "@/components/ui";

const VIEW_SELECT = `max-w-full ${SELECT}`;

export function runLabel(run: Run): string {
  return `#${run.id} · ${formatDateTime(run.started_at)} · ${run.dataset}`;
}

/**
 * View selection: last run, all runs, a single run or a dataset. Only the last two need a
 * dropdown. The state lives in the URL (see useView), so the leaderboard and the model
 * pages share it.
 */
export default function ViewControls({ refreshKey = 0 }: { refreshKey?: number }) {
  const [view, setView] = useView();
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  // null while loading or when the list could not be loaded.
  const [runList, setRunList] = useState<Run[] | null>(null);
  const runs = runList ?? [];

  // refreshKey: reload the run list after a new run finished.
  useEffect(() => {
    api.datasets().then(setDatasets).catch(() => setDatasets([]));
    api.runs().then(setRunList).catch(() => setRunList(null));
  }, [refreshKey]);

  const mode: ViewMode = view.run !== null ? "single" : view.dataset !== null ? "dataset" : view.scope;

  const changeMode = (next: ViewMode) => {
    if (next === mode) return;
    if (next === "last" || next === "all") {
      setView({ dataset: null, scope: next });
    } else if (next === "dataset") {
      // Coming from a single run, stay on its dataset; else the one of the newest finished run.
      const newestDone = runs.find((r) => r.status === "completed");
      const dataset = view.dataset ?? newestDone?.dataset ?? datasets[0]?.name;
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
          className={VIEW_SELECT}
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
          className={VIEW_SELECT}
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
          {/* The URL can name a run that is not in the list (deleted): show it as such. */}
          {!runs.some((r) => r.id === view.run) && (
            <option value={view.run}>
              #{view.run}
              {runList !== null && " (not found)"}
            </option>
          )}
        </select>
      )}
    </div>
  );
}
