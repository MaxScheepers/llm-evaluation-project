"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { api, Run } from "@/lib/api";

interface Props {
  onRunStart: () => void;
  onRunComplete: () => void;
}

export default function RunButton({ onRunStart, onRunComplete }: Props) {
  const [isRunning, setIsRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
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

  const handleClick = async () => {
    setError(null);
    try {
      const res = await api.triggerRun();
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

  return (
    <div className="flex flex-col items-end gap-2">
      <div className="flex gap-2">
        <button
          onClick={handleClick}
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
        {isRunning && (
          <button
            onClick={handleCancel}
            className="rounded-md border border-red-700 px-4 py-2 text-sm font-medium text-red-400 hover:bg-red-900/30 transition-colors"
          >
            Cancel
          </button>
        )}
      </div>
      {error && <p className="text-xs text-red-400">{error}</p>}
    </div>
  );
}
