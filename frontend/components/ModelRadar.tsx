"use client";

import {
  PolarAngleAxis,
  PolarGrid,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Tooltip,
} from "recharts";

interface Props {
  scores: { category: string; avg_score: number }[];
}

export default function ModelRadar({ scores }: Props) {
  const data = scores.map((s) => ({
    category: s.category.charAt(0).toUpperCase() + s.category.slice(1),
    score: Number(s.avg_score.toFixed(3)),
  }));

  return (
    <div className="rounded-lg border border-gray-800 bg-gray-900 p-4">
      <h2 className="mb-4 text-sm font-medium text-gray-400 uppercase tracking-wider">
        Scores by Category
      </h2>
      <ResponsiveContainer width="100%" height={280}>
        <RadarChart data={data}>
          <PolarGrid stroke="#374151" />
          <PolarAngleAxis dataKey="category" tick={{ fill: "#9ca3af", fontSize: 13 }} />
          <Radar
            name="Score"
            dataKey="score"
            stroke="#6366f1"
            fill="#6366f1"
            fillOpacity={0.3}
          />
          <Tooltip
            contentStyle={{ backgroundColor: "#111827", border: "1px solid #374151", borderRadius: 6 }}
            labelStyle={{ color: "#f3f4f6" }}
            itemStyle={{ color: "#818cf8" }}
          />
        </RadarChart>
      </ResponsiveContainer>
    </div>
  );
}
