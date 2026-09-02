"use client";

import { useCallback, useEffect, useState } from "react";
import { api, ModelRow } from "@/lib/api";
import LeaderboardChart from "@/components/LeaderboardChart";
import LeaderboardTable from "@/components/LeaderboardTable";
import RunButton from "@/components/RunButton";

export default function LeaderboardPage() {
  const [data, setData] = useState<ModelRow[]>([]);
  const [isRunning, setIsRunning] = useState(false);
  const [loading, setLoading] = useState(true);

  const fetchLeaderboard = useCallback(async () => {
    try {
      const rows = await api.leaderboard();
      setData(rows);
    } catch {
      // backend not reachable yet — stay empty
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchLeaderboard();
  }, [fetchLeaderboard]);

  const handleReset = async () => {
    await api.resetResults();
    setData([]);
  };

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-2xl font-bold">Leaderboard</h2>
          <p className="text-sm text-gray-400 mt-1">
            Models ranked by overall score (correctness 60%, latency 20%, consistency 20%)
          </p>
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
          <LeaderboardTable data={data} isRunning={isRunning} onReset={handleReset} />
        </>
      )}
    </div>
  );
}
