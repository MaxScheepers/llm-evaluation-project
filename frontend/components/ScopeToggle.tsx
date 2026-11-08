"use client";

import { Scope } from "@/lib/api";

interface Props {
  /** null = a single run is selected, so neither button is active. */
  scope: Scope | null;
  onChange: (scope: Scope) => void;
}

const OPTIONS: { value: Scope; label: string }[] = [
  { value: "last", label: "Last Run" },
  { value: "all", label: "All Runs" },
];

export default function ScopeToggle({ scope, onChange }: Props) {
  return (
    <div role="group" aria-label="Statistics scope" className="inline-flex rounded-lg border border-gray-700 bg-gray-900 p-0.5">
      {OPTIONS.map((o) => (
        <button
          key={o.value}
          type="button"
          aria-pressed={scope === o.value}
          onClick={() => onChange(o.value)}
          className={`rounded-md px-3 py-1 text-xs font-medium transition-colors ${
            scope === o.value ? "bg-indigo-600 text-white" : "text-gray-400 hover:text-gray-200"
          }`}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}
