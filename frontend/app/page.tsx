"use client";

import { Suspense, useCallback, useEffect, useState } from "react";
import { api, ModelRow, Run } from "@/lib/api";
import { useScope } from "@/lib/useScope";
import ScopeToggle from "@/components/ScopeToggle";
import LeaderboardChart from "@/components/LeaderboardChart";
import LeaderboardTable from "@/components/LeaderboardTable";
import RunButton from "@/components/RunButton";

function Leaderboard() {
  const [scope, setScope] = useScope();
  const [data, setData] = useState<ModelRow[]>([]);
  const [lastRun, setLastRun] = useState<Run | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [loading, setLoading] = useState(true);

  const fetchLeaderboard = useCallback(async () => {
    try {
      const [rows, runs] = await Promise.all([api.leaderboard(scope), api.runs()]);
      setData(rows);
      setLastRun(runs.find((r) => r.status === "completed") ?? null);
    } catch {
      // backend not reachable yet — stay empty
    } finally {
      setLoading(false);
    }
  }, [scope]);

  useEffect(() => {
    fetchLeaderboard();
  }, [fetchLeaderboard]);

  const handleReset = async () => {
    if (!window.confirm("Delete all results and runs? This cannot be undone.")) return;
    await api.resetResults();
    setData([]);
  };

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-2xl font-bold">Leaderboard</h2>
          <p className="text-sm text-gray-400 mt-1">
            Models ranked by overall score (correctness 75%, consistency 25%). Without
            consistency, the overall score is the correctness. Latency is shown for reference only.
          </p>
          <div className="mt-3 flex items-center gap-3">
            <ScopeToggle scope={scope} onChange={setScope} />
            <span className="text-xs text-gray-500">
              {scope === "last"
                ? lastRun
                  ? `Run #${lastRun.id} · ${lastRun.repetitions} rep${lastRun.repetitions === 1 ? "" : "s"}`
                  : "No completed run yet"
                : "All runs combined"}
            </span>
          </div>
        </div>
        <RunButton
          onRunStart={() => setIsRunning(true)}
          onRunComplete={() => {
            setIsRunning(false);
            fetchLeaderboard();
          }}
        />
      </div>

      {loading ? (
        <p className="text-gray-500 text-sm">Loading…</p>
      ) : (
        <>
          {data.length > 0 && <LeaderboardChart data={data} />}
          <LeaderboardTable data={data} scope={scope} isRunning={isRunning} onReset={handleReset} />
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
