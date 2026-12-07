"use client";

import { useEffect, useRef, useState } from "react";
import { api, Dataset, errorText, Run, RunConfig, RunPlan } from "@/lib/api";

interface Props {
  onRunStart: () => void;
  /** The run is over: completed, failed or cancelled. */
  onRunEnd: () => void;
}

// How often a running evaluation is checked for completion. Runs take minutes, so a
// slow poll is enough and keeps the backend log quiet.
const POLL_INTERVAL_MS = 15000;
// The backend shows a 95% range only from this many tasks (stats.MIN_TASKS_FOR_CI).
const MIN_TASKS_FOR_RANGE = 10;

export default function RunButton({ onRunStart, onRunEnd }: Props) {
  const [isRunning, setIsRunning] = useState(false);
  const [showModal, setShowModal] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [config, setConfig] = useState<RunConfig>({ dataset: "", repetitions: 1, tasks_per_category: 3 });
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [datasetsError, setDatasetsError] = useState<string | null>(null);
  const [plan, setPlan] = useState<RunPlan | null>(null);
  const [planError, setPlanError] = useState(false);
  // The effects below outlive a render; the ref gives them the current callbacks, so a
  // view changed during a run is the one that gets refreshed.
  const callbacks = useRef({ onRunStart, onRunEnd });
  useEffect(() => {
    callbacks.current = { onRunStart, onRunEnd };
  });

  const markRunning = () => {
    setIsRunning(true);
    callbacks.current.onRunStart();
  };

  // A reload loses the local state, so ask the backend whether a run is in progress.
  useEffect(() => {
    let stale = false;
    api
      .runs()
      .then((runs) => {
        if (!stale && runs.some((r) => r.status === "running")) markRunning();
      })
      .catch(() => {
        // backend not reachable: nothing to resume
      });
    return () => {
      stale = true;
    };
  }, []);

  // Poll while a run is in progress.
  useEffect(() => {
    if (!isRunning) return;
    let stale = false;
    const interval = setInterval(async () => {
      try {
        const [latest]: Run[] = await api.runs();
        if (stale || !latest || latest.status === "running") return;
        stale = true; // report the end only once
        setIsRunning(false);
        if (latest.status === "failed") setError("Run failed. Check backend logs.");
        callbacks.current.onRunEnd();
      } catch {
        // network hiccup — keep polling
      }
    }, POLL_INTERVAL_MS);
    return () => {
      stale = true;
      clearInterval(interval);
    };
  }, [isRunning]);

  const handleStartRun = async () => {
    setShowModal(false);
    setError(null);
    try {
      const outcome = await api.triggerRun(config);
      markRunning(); // "busy": started elsewhere (another tab), follow that run
      if (outcome === "busy") setError("A run is already in progress.");
    } catch (e) {
      setError(errorText(e));
    }
  };

  const handleCancel = async () => {
    try {
      await api.cancelRun();
    } catch (e) {
      // Not accepted: keep polling, which notices when the run is over.
      setError(`Cancel failed: ${errorText(e)}`);
      return;
    }
    setError(null);
    setIsRunning(false);
    callbacks.current.onRunEnd();
  };

  useEffect(() => {
    if (!showModal) return;
    api
      .datasets()
      .then((list) => {
        setDatasets(list);
        setDatasetsError(null);
      })
      .catch((e) => {
        setDatasets([]);
        setDatasetsError(errorText(e));
      });
  }, [showModal]);

  // The estimate comes from the backend, so it uses the real model and task lists.
  // It needs a dataset: the task count depends on it.
  useEffect(() => {
    if (!showModal || config.dataset === "") return;
    let stale = false;
    setPlan(null);
    setPlanError(false);
    api
      .runPlan(config)
      .then((p) => {
        if (!stale) setPlan(p);
      })
      .catch(() => {
        if (!stale) setPlanError(true);
      });
    return () => {
      stale = true;
    };
  }, [showModal, config]);

  return (
    <>
      {/* ml-auto: stays on the right, also when it wraps below the view controls. */}
      <div className="ml-auto flex flex-col items-end gap-2">
        <div className="flex gap-2">
          {isRunning && (
            <button
              onClick={handleCancel}
              className="h-[30px] rounded-md border border-red-700 px-3 text-xs font-medium text-red-400 hover:bg-red-900/30 transition-colors"
            >
              Cancel
            </button>
          )}
          <button
            onClick={() => !isRunning && setShowModal(true)}
            disabled={isRunning}
            className="flex h-[30px] items-center gap-1.5 whitespace-nowrap rounded-md bg-indigo-600 px-3 text-xs font-medium text-white hover:bg-indigo-500 disabled:opacity-60 disabled:cursor-not-allowed transition-colors"
          >
            {isRunning && (
              <svg className="h-3 w-3 animate-spin" viewBox="0 0 24 24" fill="none">
                <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v4a4 4 0 00-4 4H4z" />
              </svg>
            )}
            {isRunning ? "Running…" : "Run Evaluation"}
          </button>
        </div>
        {error && <p className="text-xs text-red-400">{error}</p>}
      </div>

      {showModal && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4 backdrop-blur-sm"
          onClick={(e) => e.target === e.currentTarget && setShowModal(false)}
        >
          <div className="max-h-full w-full max-w-md overflow-y-auto rounded-xl bg-gray-900 border border-gray-700 p-6 shadow-2xl">
            <h2 className="text-lg font-semibold text-white mb-1">Configure Run</h2>
            <p className="text-sm text-gray-400 mb-6">
              Fewer repetitions and tasks make a faster run. 1 repetition is enough to compare
              models.
            </p>

            {/* Dataset: no default, the user has to pick one */}
            <div className="mb-5">
              <label className="block text-sm font-medium text-gray-300 mb-2">Dataset</label>
              <select
                value={config.dataset}
                onChange={(e) => setConfig({ ...config, dataset: e.target.value })}
                className="w-full rounded-md border border-gray-700 bg-gray-800 px-3 py-2 text-sm text-gray-200 focus:outline-none focus:border-indigo-500"
              >
                <option value="">Choose a dataset…</option>
                {datasets.map((d) => (
                  <option key={d.name} value={d.name}>
                    {d.name} ({d.n_tasks} tasks)
                  </option>
                ))}
              </select>
              {datasetsError && <p className="text-xs text-red-400 mt-2">{datasetsError}</p>}
            </div>

            {/* Repetitions */}
            <div className="mb-5">
              <div className="flex justify-between mb-2">
                <label className="text-sm font-medium text-gray-300">Repetitions</label>
                <span className="text-sm font-mono text-indigo-400">{config.repetitions}</span>
              </div>
              <input
                type="range"
                min={1}
                max={5}
                value={config.repetitions}
                onChange={(e) => setConfig({ ...config, repetitions: Number(e.target.value) })}
                className="w-full accent-indigo-500"
              />
              <div className="flex justify-between text-xs text-gray-500 mt-1">
                <span>1 — quick</span>
                <span>5 — thorough</span>
              </div>
              <p className="text-xs text-gray-500 mt-2">
                Models run with temperature 0 and a fixed seed, so repetitions mostly repeat
                the same answer. From 3 repetitions consistency is shown as a determinism check;
                it does not change the score.
              </p>
            </div>

            {/* Tasks per category */}
            <div className="mb-6">
              <div className="flex justify-between mb-2">
                <label className="text-sm font-medium text-gray-300">Tasks per Category</label>
                <span className="text-sm font-mono text-indigo-400">{config.tasks_per_category}</span>
              </div>
              <input
                type="range"
                min={1}
                max={10}
                value={config.tasks_per_category}
                onChange={(e) => setConfig({ ...config, tasks_per_category: Number(e.target.value) })}
                className="w-full accent-indigo-500"
              />
              <div className="flex justify-between text-xs text-gray-500 mt-1">
                <span>1</span>
                <span>10 — all</span>
              </div>
            </div>

            {/* Estimate */}
            <div className="rounded-lg bg-gray-800 px-4 py-3 mb-6 text-sm">
              {config.dataset === "" ? (
                <span className="text-gray-500">Choose a dataset to see the estimate.</span>
              ) : plan ? (
                <>
                  <span className="text-white font-medium">~{plan.evaluations} evaluations</span>
                  <span className="text-gray-500 ml-2">
                    {plan.models.length} models × {plan.tasks} tasks × {plan.repetitions} reps
                  </span>
                  <p className="text-xs text-gray-500 mt-1">
                    {plan.judge_calls} of them are graded by the judge model. It reads up to{" "}
                    {plan.max_extraction_calls} more if their format is wrong.
                  </p>
                  {plan.tasks < MIN_TASKS_FOR_RANGE && (
                    <p className="text-xs text-amber-500/80 mt-1">
                      With fewer than {MIN_TASKS_FOR_RANGE} tasks this run gets no 95% range.
                    </p>
                  )}
                </>
              ) : (
                <span className="text-gray-500">
                  {planError ? "Estimate unavailable (backend not reachable?)" : "Calculating estimate…"}
                </span>
              )}
            </div>

            {/* Action buttons */}
            <div className="flex gap-3 justify-end">
              <button
                onClick={() => setShowModal(false)}
                className="rounded-md border border-gray-600 px-4 py-2 text-sm font-medium text-gray-300 hover:bg-gray-800 transition-colors"
              >
                Cancel
              </button>
              <button
                onClick={handleStartRun}
                disabled={config.dataset === ""}
                className="rounded-md bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-500 disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
              >
                Start Run
              </button>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
