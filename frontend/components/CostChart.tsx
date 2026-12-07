"use client";

import {
  CartesianGrid,
  LabelList,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ModelRow } from "@/lib/api";
import { fmtUsd } from "@/lib/format";

/** Quality score against cost. Cloud models only: a local cost cannot be determined generically. */
export default function CostChart({ data }: { data: ModelRow[] }) {
  const points = data
    .filter((m) => m.ranked && m.quality_score !== null && m.cost_per_1000_usd !== null)
    .map((m) => ({
      // Model ids carry the provider as a prefix; the label only needs the model.
      name: m.name.replace(/^openrouter-[^/]*\//, ""),
      cost: m.cost_per_1000_usd as number,
      score: Number((m.quality_score as number).toFixed(2)),
    }));
  if (points.length === 0) return null;

  return (
    <div className="rounded-lg border border-gray-800 bg-gray-900 p-4">
      <h2 className="mb-1 text-sm font-medium text-gray-400 uppercase tracking-wider">Quality vs. Cost</h2>
      <p className="mb-3 text-xs text-gray-500">
        Ranked cloud models. Up and to the left is better. Judge costs are not included.
      </p>
      <div className="overflow-x-auto">
        <ResponsiveContainer width="100%" minWidth={640} height={260}>
          <ScatterChart margin={{ top: 20, right: 40, left: 0, bottom: 20 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#374151" />
            <XAxis
              type="number"
              dataKey="cost"
              domain={[0, "auto"]}
              tickFormatter={(v: number) => fmtUsd(v)}
              tick={{ fill: "#9ca3af", fontSize: 12 }}
              label={{ value: "USD per 1000 tasks", position: "insideBottom", offset: -12, fill: "#9ca3af", fontSize: 12 }}
            />
            <YAxis
              type="number"
              dataKey="score"
              name="Quality score"
              domain={[0, 5]}
              ticks={[0, 1, 2, 3, 4, 5]}
              tick={{ fill: "#9ca3af", fontSize: 12 }}
            />
            <Tooltip
              cursor={{ strokeDasharray: "3 3" }}
              formatter={(value, key) => (key === "cost" ? fmtUsd(Number(value)) : value)}
              contentStyle={{ backgroundColor: "#111827", border: "1px solid #374151", borderRadius: 6 }}
              itemStyle={{ color: "#818cf8" }}
            />
            <Scatter data={points} fill="#6366f1">
              <LabelList dataKey="name" position="top" fill="#d1d5db" fontSize={11} />
            </Scatter>
          </ScatterChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
