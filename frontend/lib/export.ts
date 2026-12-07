import { RunDetail } from "@/lib/api";

function download(filename: string, mime: string, content: string) {
  const url = URL.createObjectURL(new Blob([content], { type: mime }));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function downloadRunJson(detail: RunDetail) {
  download(`run-${detail.run.id}.json`, "application/json", JSON.stringify(detail, null, 2));
}

const CSV_COLUMNS = [
  "model_id", "task_id", "category", "run_index", "status", "quality_score", "latency_ms",
  "prompt_tokens", "completion_tokens", "cost_usd", "judge_cost_usd", "judge_model", "judge_reasoning",
  "model_answer", "reference_answer", "prompt", "finish_reason", "failure_type", "score_note", "error_message",
] as const;

function csvCell(value: unknown): string {
  if (value === null || value === undefined) return "";
  let text = String(value);
  // Spreadsheets run text that starts with = + - @ as a formula. Model answers are
  // untrusted, so strings get a leading apostrophe (numbers stay untouched).
  if (typeof value === "string" && /^[=+\-@\t\r]/.test(text)) text = `'${text}`;
  return /[",\n\r]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

export function downloadRunCsv(detail: RunDetail) {
  const lines = [CSV_COLUMNS.join(",")];
  for (const r of detail.results) {
    lines.push(CSV_COLUMNS.map((c) => csvCell(r[c])).join(","));
  }
  download(`run-${detail.run.id}.csv`, "text/csv", lines.join("\n"));
}
