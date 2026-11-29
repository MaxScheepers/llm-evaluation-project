"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ModelRow } from "@/lib/api";

interface Props {
  data: ModelRow[];
}

export default function LeaderboardChart({ data }: Props) {
  // Only ranked models: the chart reads as a ranking, the table lists the rest greyed out.
  const chartData = data
    .filter((m) => m.ranked && m.overall_score !== null)
    .map((m) => ({
      name: m.name,
      score: Number((m.overall_score ?? 0).toFixed(2)),
    }));

  return (
    <div className="rounded-lg border border-gray-800 bg-gray-900 p-4">
      <h2 className="mb-4 text-sm font-medium text-gray-400 uppercase tracking-wider">
        Overall Score
      </h2>
      <ResponsiveContainer width="100%" height={240}>
        <BarChart data={chartData} margin={{ top: 4, right: 16, left: 0, bottom: 4 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#374151" />
          <XAxis dataKey="name" tick={{ fill: "#9ca3af", fontSize: 12 }} />
          <YAxis domain={[0, 5]} ticks={[0, 1, 2, 3, 4, 5]} tick={{ fill: "#9ca3af", fontSize: 12 }} />
          <Tooltip
            contentStyle={{ backgroundColor: "#111827", border: "1px solid #374151", borderRadius: 6 }}
            labelStyle={{ color: "#f3f4f6" }}
            itemStyle={{ color: "#818cf8" }}
          />
          <Bar dataKey="score" fill="#6366f1" radius={[4, 4, 0, 0]} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
