"use client";

/**
 * What the statistics are built from: the last run (whatever its dataset), all runs over
 * all datasets, one chosen run, or all runs of one chosen dataset.
 */
export type ViewMode = "last" | "all" | "single" | "dataset";

interface Props {
  mode: ViewMode;
  onChange: (mode: ViewMode) => void;
  /** No run exists (or the run list is still loading), so nothing to pick. */
  singleDisabled?: boolean;
  /** No dataset is known (the list is still loading or the backend is down). */
  datasetDisabled?: boolean;
}

const OPTIONS: { value: ViewMode; label: string }[] = [
  { value: "last", label: "Last Run" },
  { value: "all", label: "All Datasets" },
  { value: "single", label: "Single Run" },
  { value: "dataset", label: "Dataset" },
];

export default function ScopeToggle({ mode, onChange, singleDisabled = false, datasetDisabled = false }: Props) {
  const disabledHint: Partial<Record<ViewMode, string>> = {
    single: singleDisabled ? "No runs yet" : undefined,
    dataset: datasetDisabled ? "No datasets available" : undefined,
  };

  return (
    <div role="group" aria-label="Statistics scope" className="inline-flex rounded-lg border border-gray-700 bg-gray-900 p-0.5">
      {OPTIONS.map((o) => {
        const hint = disabledHint[o.value];
        const disabled = hint !== undefined;
        return (
          <button
            key={o.value}
            type="button"
            aria-pressed={mode === o.value}
            disabled={disabled}
            title={hint}
            onClick={() => onChange(o.value)}
            className={`rounded-md px-3 py-1 text-xs font-medium transition-colors ${
              mode === o.value
                ? "bg-indigo-600 text-white"
                : disabled
                  ? "text-gray-600 cursor-not-allowed"
                  : "text-gray-400 hover:text-gray-200"
            }`}
          >
            {o.label}
          </button>
        );
      })}
    </div>
  );
}
