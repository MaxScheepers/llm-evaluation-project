"use client";

import { Fragment, use, useMemo, useState } from "react";
import Link from "next/link";
import { api, ApiError, errorText, RunResult } from "@/lib/api";
import { categoryLabel, fmt, fmtUsd, formatDateTime } from "@/lib/format";
import { preamblesByCategory, promptQuestion } from "@/lib/prompt";
import { useFetch } from "@/lib/useFetch";
import { useToggleSet } from "@/lib/useToggleSet";
import { LoadError, SELECT } from "@/components/ui";
import { downloadRunCsv, downloadRunJson } from "@/lib/export";
import ResultCard, { STATUS_STYLE } from "@/components/ResultCard";
import TestCount from "@/components/TestCount";

type GroupBy = "task" | "model";

function Select({
  label, value, onChange, options, format = (o) => o,
}: { label: string; value: string; onChange: (v: string) => void; options: string[]; format?: (o: string) => string }) {
  return (
    <label className="flex items-center gap-2 text-xs text-gray-500">
      {label}
      <select className={SELECT} value={value} onChange={(e) => onChange(e.target.value)}>
        <option value="">All</option>
        {options.map((o) => <option key={o} value={o}>{format(o)}</option>)}
      </select>
    </label>
  );
}

export default function RunPage({ params }: { params: Promise<{ id: string }> }) {
  const runId = Number(use(params).id);
  const validId = Number.isInteger(runId) && runId > 0;
  const { data: detail, error } = useFetch(`runs/${runId}`, () =>
    validId ? api.runDetail(runId) : Promise.resolve(null),
  );
  const [model, setModel] = useState("");
  const [category, setCategory] = useState("");
  const [status, setStatus] = useState("");
  const [groupBy, setGroupBy] = useState<GroupBy>("task");
  const [open, toggle] = useToggleSet<number>();

  const results = useMemo(() => detail?.results ?? [], [detail]);
  const preambles = useMemo(() => preamblesByCategory(results), [results]);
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

  if (!validId) return <p className="text-sm text-gray-400">Invalid run id.</p>;
  if (error !== null) {
    if (error instanceof ApiError && error.status === 404) {
      return <p className="text-sm text-gray-400">Run {runId} not found.</p>;
    }
    return <LoadError message={errorText(error)} />;
  }
  if (!detail) return <p className="text-sm text-gray-500">Loading…</p>;

  const { run } = detail;
  const count = (s: string) => results.filter((r) => r.status === s).length;
  /** Sum of a cost field; null if no result reports it. */
  const total = (pick: (r: RunResult) => number | null) => {
    const known = results.map(pick).filter((v): v is number => v !== null);
    return known.length === 0 ? null : known.reduce((a, b) => a + b, 0);
  };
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
        <span className="text-gray-400">Started: <span className="text-gray-200">{formatDateTime(run.started_at)}</span></span>
        <span className="text-gray-400">Finished: <span className="text-gray-200">{formatDateTime(run.finished_at)}</span></span>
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
        <span className="text-gray-400" title="What the tested cloud models were charged. Local models report no cost.">
          Model cost: <span className="text-gray-200">{fmtUsd(total((r) => r.cost_usd))}</span>
        </span>
        <span className="text-gray-400" title="What the cloud judge was charged. Not part of any model's cost.">
          Judge cost: <span className="text-gray-200">{fmtUsd(total((r) => r.judge_cost_usd))}</span>
        </span>
        <span className="text-gray-400">
          Results: <span className="text-gray-200">{results.length}</span>
          <span className="text-gray-500"> ({count("ok")} ok, {count("error")} error, {count("judge_error")} judge error)</span>
        </span>
      </div>

      <div className="flex flex-wrap items-center gap-4">
        <Select label="Model" value={model} onChange={setModel} options={unique((r) => r.model_name)} />
        <Select label="Category" value={category} onChange={setCategory} options={unique((r) => r.category)} format={categoryLabel} />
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
                  <span className="rounded-full px-2 py-0.5 text-xs bg-gray-800 text-gray-300">{categoryLabel(items[0].category)}</span>
                </>
              ) : (
                key
              )}
            </p>
            {groupBy === "task" && (
              <p className="text-xs text-gray-400 mt-1 whitespace-pre-wrap break-words line-clamp-3">
                {promptQuestion(items[0].prompt, preambles.get(items[0].category) ?? "")}
              </p>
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
                    <td className="px-4 py-2 text-right text-indigo-300">
                      {fmt(r.quality_score)}
                      <TestCount results={[r]} />
                    </td>
                    <td className="px-4 py-2 text-right text-gray-400">{fmt(r.latency_ms, 0)}</td>
                    <td className="px-4 py-2">
                      <span className={`rounded-full px-2 py-0.5 text-xs ${STATUS_STYLE[r.status]}`}>{r.status}</span>
                      {r.finish_reason === "length" && (
                        <span className="ml-1 text-xs text-amber-400" title="The answer reached the output limit">
                          cut off
                        </span>
                      )}
                    </td>
                    <td className="px-4 py-2 text-gray-400" title={r.model_answer ?? ""}>
                      <div className="w-40 truncate lg:w-64 xl:w-80">{r.model_answer ?? "–"}</div>
                    </td>
                  </tr>
                  {open.has(r.id) && (
                    <tr className="border-b border-gray-800">
                      <td colSpan={6} className="p-0">
                        <div className="sticky left-0 w-[100cqw]">
                          <ResultCard r={r} showPrompt={groupBy === "model"} preamble={preambles.get(r.category) ?? ""} />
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
