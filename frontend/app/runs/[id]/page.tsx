"use client";

import { Fragment, use, useEffect, useMemo, useState } from "react";
import Link from "next/link";
import { api, RunDetail, RunResult } from "@/lib/api";
import { downloadRunCsv, downloadRunJson } from "@/lib/export";
import ResultCard, { STATUS_STYLE } from "@/components/ResultCard";

const SELECT =
  "rounded-md border border-gray-700 bg-gray-900 px-2 py-1 text-xs text-gray-200 focus:outline-none focus:border-indigo-500";

type GroupBy = "task" | "model";

function Select({
  label, value, onChange, options,
}: { label: string; value: string; onChange: (v: string) => void; options: string[] }) {
  return (
    <label className="flex items-center gap-2 text-xs text-gray-500">
      {label}
      <select className={SELECT} value={value} onChange={(e) => onChange(e.target.value)}>
        <option value="">All</option>
        {options.map((o) => <option key={o} value={o}>{o}</option>)}
      </select>
    </label>
  );
}

export default function RunPage({ params }: { params: Promise<{ id: string }> }) {
  const runId = Number(use(params).id);
  const [detail, setDetail] = useState<RunDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [model, setModel] = useState("");
  const [category, setCategory] = useState("");
  const [status, setStatus] = useState("");
  const [groupBy, setGroupBy] = useState<GroupBy>("task");
  const [open, setOpen] = useState<Set<number>>(new Set());

  useEffect(() => {
    if (!Number.isInteger(runId) || runId < 1) {
      setError("Invalid run id.");
      return;
    }
    api.runDetail(runId).then(setDetail).catch(() => setError(`Run ${runId} not found.`));
  }, [runId]);

  const results = useMemo(() => detail?.results ?? [], [detail]);
  const filtered = useMemo(
    () => results.filter(
      (r) => (!model || r.model_name === model) && (!category || r.category === category) && (!status || r.status === status),
    ),
    [results, model, category, status],
  );

  // Groups keep the order of the results (sorted by category, task, model, repetition).
  const groups = useMemo(() => {
    const map = new Map<string, RunResult[]>();
    for (const r of filtered) {
      const key = groupBy === "task" ? r.task_id : r.model_name;
      map.set(key, [...(map.get(key) ?? []), r]);
    }
    return Array.from(map.entries());
  }, [filtered, groupBy]);

  const toggle = (id: number) =>
    setOpen((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });

  if (error) return <p className="text-sm text-gray-400">{error}</p>;
  if (!detail) return <p className="text-sm text-gray-500">Loading…</p>;

  const { run } = detail;
  const count = (s: string) => results.filter((r) => r.status === s).length;
  const unique = (pick: (r: RunResult) => string) => Array.from(new Set(results.map(pick))).sort();

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center gap-4">
        <Link href="/runs" className="text-sm text-gray-400 hover:text-gray-200 transition-colors">← Runs</Link>
        <h2 className="text-2xl font-bold">Run #{run.id}</h2>
        <Link
          href={`/?dataset=${encodeURIComponent(run.dataset)}&run=${run.id}`}
          className="text-sm text-indigo-400 hover:text-indigo-300"
        >
          Leaderboard of this run →
        </Link>
      </div>

      <div className="rounded-lg border border-gray-800 bg-gray-900 px-4 py-3 text-sm grid grid-cols-2 md:grid-cols-4 gap-x-6 gap-y-2">
        <span className="text-gray-400">Dataset: <span className="text-gray-200">{run.dataset}</span></span>
        <span className="text-gray-400">Status: <span className="text-gray-200">{run.status}</span></span>
        <span className="text-gray-400">Repetitions: <span className="text-gray-200">{run.repetitions}</span></span>
        <span className="text-gray-400">Tasks per category: <span className="text-gray-200">{run.tasks_per_category ?? "all"}</span></span>
        <span className="text-gray-400">Started: <span className="text-gray-200">{run.started_at}</span></span>
        <span className="text-gray-400">Finished: <span className="text-gray-200">{run.finished_at ?? "–"}</span></span>
        <span className="text-gray-400">
          Judge: <span className="text-gray-200">{run.judge_model ?? "–"}</span>
          {run.judge_prompt_hash && (
            <span className="text-gray-500" title="Fingerprint of the judge prompt"> · prompt {run.judge_prompt_hash}</span>
          )}
        </span>
        <span className="text-gray-400">
          Sampling:{" "}
          <span className="text-gray-200">
            {run.generation_config
              ? Object.entries(run.generation_config).map(([k, v]) => `${k} ${v}`).join(", ")
              : "not recorded"}
          </span>
        </span>
        <span className="text-gray-400" title="Version of the scoring formulas. Scores of different versions are not comparable.">
          Scoring: <span className="text-gray-200">v{run.scoring_version ?? 1}</span>
        </span>
        <span className="text-gray-400">
          Results: <span className="text-gray-200">{results.length}</span>
          <span className="text-gray-500"> ({count("ok")} ok, {count("error")} error, {count("judge_error")} judge error)</span>
        </span>
      </div>

      <div className="flex flex-wrap items-center gap-4">
        <Select label="Model" value={model} onChange={setModel} options={unique((r) => r.model_name)} />
        <Select label="Category" value={category} onChange={setCategory} options={unique((r) => r.category)} />
        <Select label="Status" value={status} onChange={setStatus} options={["ok", "error", "judge_error"]} />
        <label className="flex items-center gap-2 text-xs text-gray-500">
          Group by
          <select className={SELECT} value={groupBy} onChange={(e) => setGroupBy(e.target.value as GroupBy)}>
            <option value="task">Task</option>
            <option value="model">Model</option>
          </select>
        </label>
        <span className="text-xs text-gray-500">{filtered.length} shown</span>
        <span className="ml-auto flex gap-2">
          <button onClick={() => downloadRunJson(detail)} className="rounded-md border border-gray-700 px-3 py-1 text-xs text-gray-300 hover:bg-gray-800">
            Download JSON
          </button>
          <button onClick={() => downloadRunCsv(detail)} className="rounded-md border border-gray-700 px-3 py-1 text-xs text-gray-300 hover:bg-gray-800">
            Download CSV
          </button>
        </span>
      </div>

      {groups.length === 0 && <p className="text-sm text-gray-500">No results match the filters.</p>}

      {groups.map(([key, items]) => (
        <div key={key} className="rounded-lg border border-gray-800 bg-gray-900 overflow-x-auto [container-type:inline-size]">
          <div className="px-4 py-3 border-b border-gray-800">
            <p className="text-sm font-medium text-gray-200">
              {groupBy === "task" ? (
                <>
                  <span className="font-mono text-xs text-gray-400 mr-2">{key}</span>
                  <span className="rounded-full px-2 py-0.5 text-xs bg-gray-800 text-gray-300">{items[0].category}</span>
                </>
              ) : (
                key
              )}
            </p>
            {groupBy === "task" && (
              <p className="text-xs text-gray-400 mt-1 whitespace-pre-wrap break-words line-clamp-3">{items[0].prompt}</p>
            )}
          </div>
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-gray-800 text-gray-500 text-xs uppercase tracking-wider">
                <th className="px-4 py-2 text-left">{groupBy === "task" ? "Model" : "Task"}</th>
                <th className="px-4 py-2 text-right">Rep</th>
                <th className="px-4 py-2 text-right">Score</th>
                <th className="px-4 py-2 text-right">Latency (ms)</th>
                <th className="px-4 py-2 text-left">Status</th>
                <th className="px-4 py-2 text-left">Answer</th>
              </tr>
            </thead>
            <tbody>
              {items.map((r) => (
                <Fragment key={r.id}>
                  <tr onClick={() => toggle(r.id)} className="border-b border-gray-800 hover:bg-gray-800/50 cursor-pointer transition-colors">
                    <td className="px-4 py-2 text-gray-300">
                      <span className="mr-2 text-gray-600">{open.has(r.id) ? "▾" : "▸"}</span>
                      {groupBy === "task" ? r.model_name : r.task_id}
                    </td>
                    <td className="px-4 py-2 text-right text-gray-400">{r.run_index + 1}</td>
                    <td className="px-4 py-2 text-right text-indigo-300">{r.correctness_score === null ? "–" : r.correctness_score.toFixed(2)}</td>
                    <td className="px-4 py-2 text-right text-gray-400">{r.latency_ms === null ? "–" : r.latency_ms.toFixed(0)}</td>
                    <td className="px-4 py-2">
                      <span className={`rounded-full px-2 py-0.5 text-xs ${STATUS_STYLE[r.status]}`}>{r.status}</span>
                    </td>
                    <td className="px-4 py-2 text-gray-400" title={r.model_answer ?? ""}>
                      <div className="w-40 truncate lg:w-64 xl:w-80">{r.model_answer ?? "–"}</div>
                    </td>
                  </tr>
                  {open.has(r.id) && (
                    <tr className="border-b border-gray-800">
                      <td colSpan={6} className="p-0">
                        <div className="sticky left-0 w-[100cqw]">
                          <ResultCard r={r} showPrompt={groupBy === "model"} />
                        </div>
                      </td>
                    </tr>
                  )}
                </Fragment>
              ))}
            </tbody>
          </table>
        </div>
      ))}
    </div>
  );
}
