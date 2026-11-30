"use client";

import { useState } from "react";
import {
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Tooltip,
} from "recharts";

interface Props {
  scores: { category: string; avg_score: number }[];
}

/** Category label with one word per line, for narrow charts. */
function StackedTick({ x, y, textAnchor, payload }: {
  x?: number;
  y?: number;
  textAnchor?: "start" | "middle" | "end";
  payload?: { value: string };
}) {
  const words = payload?.value.split("_") ?? [];
  return (
    <text x={x} y={y} textAnchor={textAnchor} fill="#9ca3af" fontSize={11}>
      {words.map((word, i) => (
        // The first line moves up so that the block stays centred on the spoke.
        <tspan key={i} x={x} dy={i === 0 ? `${0.35 - (words.length - 1) * 0.55}em` : "1.1em"}>
          {word}
        </tspan>
      ))}
    </text>
  );
}

export default function ModelRadar({ scores }: Props) {
  // On a phone, long category names would be cut off at the sides.
  const [narrow, setNarrow] = useState(false);
  const data = scores.map((s) => ({
    category: s.category.charAt(0).toUpperCase() + s.category.slice(1),
    score: Number(s.avg_score.toFixed(3)),
  }));

  return (
    <div className="rounded-lg border border-gray-800 bg-gray-900 p-4">
      <h2 className="text-sm font-medium text-gray-400 uppercase tracking-wider">
        Scores by Category
      </h2>
      <p className="mb-4 mt-1 text-xs text-gray-500">From 0 in the middle to 5 on the outer ring.</p>
      <ResponsiveContainer width="100%" height={280} onResize={(width) => setNarrow(width < 500)}>
        <RadarChart data={data} outerRadius={narrow ? "52%" : "80%"}>
          <PolarGrid stroke="#374151" />
          <PolarAngleAxis
            dataKey="category"
            tick={narrow ? <StackedTick /> : { fill: "#9ca3af", fontSize: 13 }}
          />
          {/* A fixed scale: without it the outer ring is not 5, and two models' charts
              cannot be compared. No numbers in the chart; the tooltip shows the score. */}
          <PolarRadiusAxis domain={[0, 5]} ticks={[1, 2, 3, 4, 5]} tick={false} axisLine={false} />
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
