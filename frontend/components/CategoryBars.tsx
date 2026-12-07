import { ModelRow } from "@/lib/api";
import { categoryLabel } from "@/lib/format";

/**
 * One model's score per category (All Datasets: per dataset) as horizontal bars, with the
 * mean of all ranked models as a tick: whether the model is strong or weak there, compared
 * with the field.
 */
export default function CategoryBars({ row, board, byDataset }: { row: ModelRow; board: ModelRow[]; byDataset: boolean }) {
  const keys = Object.keys(row.breakdown).sort();
  if (keys.length === 0) return null;
  const ranked = board.filter((m) => m.ranked);
  const fieldMean = (key: string): number | null => {
    const values = ranked.map((m) => m.breakdown[key]).filter((v): v is number => v !== undefined);
    return values.length > 0 ? values.reduce((a, b) => a + b, 0) / values.length : null;
  };

  return (
    <div className="rounded-lg border border-gray-800 bg-gray-900 p-4">
      <h2 className="text-sm font-medium text-gray-400 uppercase tracking-wider">
        Scores by {byDataset ? "dataset" : "category"}
      </h2>
      <p className="mb-4 mt-1 text-xs text-gray-500">
        0 to 5, on the tasks of the quality score. The white tick is the mean of all ranked models.
      </p>
      <div className="space-y-3">
        {keys.map((key) => {
          const score = row.breakdown[key];
          const mean = fieldMean(key);
          return (
            <div key={key} className="grid grid-cols-[10rem_1fr_3rem] items-center gap-3 text-sm">
              <span className="truncate text-gray-300" title={key}>
                {byDataset ? key : categoryLabel(key)}
              </span>
              <div className="relative h-4 rounded bg-gray-800">
                <div className="h-4 rounded bg-indigo-500" style={{ width: `${(score / 5) * 100}%` }} />
                {mean !== null && (
                  <div
                    className="absolute -top-1 h-6 w-0.5 bg-gray-100"
                    style={{ left: `calc(${(mean / 5) * 100}% - 1px)` }}
                    title={`Mean of all ranked models: ${mean.toFixed(2)}`}
                  />
                )}
              </div>
              <span className="text-right font-medium text-indigo-300">{score.toFixed(2)}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
