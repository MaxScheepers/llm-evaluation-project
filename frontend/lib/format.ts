/** Formatting helpers shared by the pages. */

/** A number with fixed decimals; "–" when there is no value. */
export function fmt(n: number | null, digits = 2): string {
  return n === null ? "–" : n.toFixed(digits);
}

/** A cost in USD; small amounts keep enough digits to differ from zero. "–" when unknown. */
export function fmtUsd(n: number | null): string {
  if (n === null) return "–";
  if (n === 0) return "$0";
  return n >= 0.01 ? `$${n.toFixed(2)}` : `$${n.toPrecision(2)}`;
}

/** A share from 0 to 1 as a percentage; "–" when there is none. */
export function fmtPercent(n: number | null): string {
  return n === null ? "–" : `${Math.round(n * 100)}%`;
}

/**
 * The backend stores times with SQLite's datetime('now'): UTC, "YYYY-MM-DD HH:MM:SS",
 * without a zone. Parsed as it is, a browser would read it as local time (or not at all).
 */
export function parseUtc(value: string): Date {
  return new Date(`${value.replace(" ", "T")}Z`);
}

/** A backend time in the viewer's time zone, "YYYY-MM-DD HH:MM". */
export function formatDateTime(value: string | null): string {
  if (value === null) return "–";
  const date = parseUtc(value);
  if (Number.isNaN(date.getTime())) return value;
  const pad = (n: number) => String(n).padStart(2, "0");
  return (
    `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ` +
    `${pad(date.getHours())}:${pad(date.getMinutes())}`
  );
}

/** Time between two backend times, e.g. "2 min 5 s"; "–" while there is no end. */
export function formatDuration(start: string, end: string | null): string {
  if (end === null) return "–";
  const seconds = Math.round((parseUtc(end).getTime() - parseUtc(start).getTime()) / 1000);
  if (Number.isNaN(seconds)) return "–";
  return seconds >= 60 ? `${Math.floor(seconds / 60)} min ${seconds % 60} s` : `${seconds} s`;
}

/** Model ids carry the provider as a prefix ("openrouter-google/…", "ollama-…"); charts only need the model. */
export function shortModelName(name: string): string {
  return name.replace(/^openrouter-[^/]*\//, "").replace(/^ollama-/, "");
}

/** "case_handover" → "Case handover". */
export function categoryLabel(category: string): string {
  const words = category.replace(/_/g, " ");
  return words.charAt(0).toUpperCase() + words.slice(1);
}
