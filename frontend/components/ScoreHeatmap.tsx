"use client";

import { ModelRow } from "@/lib/api";
import { categoryLabel, shortModelName } from "@/lib/format";

/** Red at 0, amber at 2.5, green at 5: the hue runs from 0 to 120 degrees. */
function cellColor(score: number): string {
  const hue = Math.round((Math.min(Math.max(score, 0), 5) / 5) * 120);
  return `hsl(${hue} 55% 28%)`;
}

/**
 * Models × categories (allrounder: × datasets), each cell the model's mean score there.
 * It shows where the models differ, which a single quality score hides.
 */
export default function ScoreHeatmap({ data, byDataset }: { data: ModelRow[]; byDataset: boolean }) {
  const rows = data.filter((m) => m.ranked && Object.keys(m.breakdown).length > 0);
  const columns = Array.from(new Set(rows.flatMap((m) => Object.keys(m.breakdown)))).sort();
  if (rows.length === 0 || columns.length === 0) return null;

  return (
    <div className="rounded-lg border border-gray-800 bg-gray-900 p-4">
      <h2 className="mb-1 text-sm font-medium text-gray-400 uppercase tracking-wider">
        Scores by {byDataset ? "dataset" : "category"}
      </h2>
      <p className="mb-3 text-xs text-gray-500">
        {byDataset
          ? "Each model's quality score per dataset, 0 (red) to 5 (green)."
          : "Each model's mean score per category on the tasks of its quality score, 0 (red) to 5 (green)."}
      </p>
      <div className="overflow-x-auto">
        <table className="w-full border-separate border-spacing-1 text-sm">
          <thead>
            <tr className="text-xs text-gray-400">
              <th className="px-2 py-1 text-left font-medium">Model</th>
              {columns.map((c) => (
                <th key={c} className="px-2 py-1 text-center font-medium">
                  {byDataset ? c : categoryLabel(c)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((m) => (
              <tr key={m.model_id}>
                <td className="whitespace-nowrap px-2 py-1 text-gray-300" title={m.name}>
                  {shortModelName(m.name)}
                </td>
                {columns.map((c) => {
                  const score = m.breakdown[c];
                  return (
                    <td
                      key={c}
                      className="min-w-24 rounded px-2 py-2 text-center font-medium text-gray-100"
                      style={score === undefined ? undefined : { backgroundColor: cellColor(score) }}
                    >
                      {score === undefined ? <span className="text-gray-600">–</span> : score.toFixed(2)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
