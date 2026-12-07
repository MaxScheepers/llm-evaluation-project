"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
  ErrorBar,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ModelRow } from "@/lib/api";
import { shortModelName } from "@/lib/format";

interface Props {
  data: ModelRow[];
}

export default function LeaderboardChart({ data }: Props) {
  // Only ranked models: the chart reads as a ranking, the table lists the rest greyed out.
  const chartData = data
    .filter((m) => m.ranked && m.quality_score !== null)
    .map((m) => {
      const score = m.quality_score ?? 0;
      return {
        name: shortModelName(m.name),
        score: Number(score.toFixed(2)),
        // ErrorBar wants offsets from the bar top, not absolute bounds: [below, above].
        // null draws no whisker (fewer than 10 tasks, or no range in the allrounder).
        ci:
          m.ci_low !== null && m.ci_high !== null
            ? [Math.max(0, score - m.ci_low), Math.max(0, m.ci_high - score)]
            : null,
      };
    });

  return (
    <div className="rounded-lg border border-gray-800 bg-gray-900 p-4">
      <h2 className="mb-4 text-sm font-medium text-gray-400 uppercase tracking-wider">
        Quality Score
      </h2>
      <p className="-mt-3 mb-3 text-xs text-gray-500">
        Whiskers: 95% range for the mean if other, similar tasks of the same categories had been
        asked; variation from the judge, prompt wording and model randomness is not included.
      </p>
      {/* A minimum width with sideways scrolling: narrower, the model names get dropped. */}
      <div className="overflow-x-auto">
        <ResponsiveContainer width="100%" minWidth={640} height={240}>
          <BarChart data={chartData} margin={{ top: 4, right: 16, left: 0, bottom: 4 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#374151" />
            <XAxis dataKey="name" interval={0} tick={{ fill: "#9ca3af", fontSize: 12 }} />
            <YAxis domain={[0, 5]} ticks={[0, 1, 2, 3, 4, 5]} tick={{ fill: "#9ca3af", fontSize: 12 }} />
            <Tooltip
              contentStyle={{ backgroundColor: "#111827", border: "1px solid #374151", borderRadius: 6 }}
              labelStyle={{ color: "#f3f4f6" }}
              itemStyle={{ color: "#818cf8" }}
            />
            <Bar dataKey="score" fill="#6366f1" radius={[4, 4, 0, 0]}>
              <ErrorBar dataKey="ci" width={6} strokeWidth={1.5} stroke="#d1d5db" direction="y" />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
