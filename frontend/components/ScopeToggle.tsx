"use client";

/** What the statistics are built from: the last run, all runs pooled, or one chosen run. */
export type ViewMode = "last" | "all" | "single";

interface Props {
  mode: ViewMode;
  onChange: (mode: ViewMode) => void;
  /** No run in this view (or the run list is still loading), so nothing to pick. */
  singleDisabled?: boolean;
}

const OPTIONS: { value: ViewMode; label: string }[] = [
  { value: "last", label: "Last Run" },
  { value: "all", label: "All Runs" },
  { value: "single", label: "Single Run" },
];

export default function ScopeToggle({ mode, onChange, singleDisabled = false }: Props) {
  return (
    <div role="group" aria-label="Statistics scope" className="inline-flex rounded-lg border border-gray-700 bg-gray-900 p-0.5">
      {OPTIONS.map((o) => {
        const disabled = o.value === "single" && singleDisabled;
        return (
          <button
            key={o.value}
            type="button"
            aria-pressed={mode === o.value}
            disabled={disabled}
            title={disabled ? "No run in this view" : undefined}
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
