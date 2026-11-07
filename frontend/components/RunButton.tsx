"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { api, Run, RunConfig } from "@/lib/api";

interface Props {
  onRunStart: () => void;
  onRunComplete: () => void;
}

export default function RunButton({ onRunStart, onRunComplete }: Props) {
  const [isRunning, setIsRunning] = useState(false);
  const [showModal, setShowModal] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [config, setConfig] = useState<RunConfig>({ repetitions: 1, tasks_per_category: 3 });
  const intervalRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const stopPolling = useCallback(() => {
    if (intervalRef.current) {
      clearInterval(intervalRef.current);
      intervalRef.current = null;
    }
  }, []);

  useEffect(() => () => stopPolling(), [stopPolling]);

  const startPolling = useCallback(() => {
    intervalRef.current = setInterval(async () => {
      try {
        const runs: Run[] = await api.runs();
        const latest = runs[0];
        if (!latest) return;
        if (latest.status === "completed" || latest.status === "failed") {
          stopPolling();
          setIsRunning(false);
          if (latest.status === "completed") onRunComplete();
          else setError("Run failed. Check backend logs.");
        }
      } catch {
        // network hiccup — keep polling
      }
    }, 3000);
  }, [stopPolling, onRunComplete]);

  const handleStartRun = async () => {
    setShowModal(false);
    setError(null);
    try {
      const res = await api.triggerRun(config);
      if (res.status === 202) {
        setIsRunning(true);
        onRunStart();
        startPolling();
      } else if (res.status === 409) {
        setError("A run is already in progress.");
      } else {
        setError(`Unexpected response: ${res.status}`);
      }
    } catch {
      setError("Could not reach the backend.");
    }
  };

  const handleCancel = async () => {
    try {
      await api.cancelRun();
      stopPolling();
      setIsRunning(false);
    } catch {
      setError("Could not reach the backend.");
    }
  };

  const estimatedEvaluations = config.repetitions * config.tasks_per_category * 3;

  return (
    <>
      <div className="flex flex-col items-end gap-2">
        <div className="flex gap-2">
          {isRunning && (
            <button
              onClick={handleCancel}
              className="rounded-md border border-red-700 px-4 py-2 text-sm font-medium text-red-400 hover:bg-red-900/30 transition-colors"
            >
              Cancel
            </button>
          )}
          <button
            onClick={() => !isRunning && setShowModal(true)}
            disabled={isRunning}
            className="flex items-center gap-2 rounded-md bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-500 disabled:opacity-60 disabled:cursor-not-allowed transition-colors"
          >
            {isRunning && (
              <svg className="h-4 w-4 animate-spin" viewBox="0 0 24 24" fill="none">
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
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-sm"
          onClick={(e) => e.target === e.currentTarget && setShowModal(false)}
        >
          <div className="w-full max-w-md rounded-xl bg-gray-900 border border-gray-700 p-6 shadow-2xl">
            <h2 className="text-lg font-semibold text-white mb-1">Configure Run</h2>
            <p className="text-sm text-gray-400 mb-6">
              Fewer reps and tasks = faster run. Good starting point: 1 rep, 2 tasks.
            </p>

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
                Consistency is only measured from 3 repetitions. Below that, the score uses
                correctness and latency only.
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
              <span className="text-white font-medium">~{estimatedEvaluations} evaluations</span>
              <span className="text-gray-500 ml-2">
                3 models × {config.tasks_per_category} tasks × {config.repetitions} reps
              </span>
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
                className="rounded-md bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-500 transition-colors"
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
