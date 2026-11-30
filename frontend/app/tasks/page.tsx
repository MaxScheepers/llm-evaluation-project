"use client";

import { Fragment, useEffect, useMemo, useState } from "react";
import { api, Dataset, Task } from "@/lib/api";

const SELECT =
  "rounded-md border border-gray-700 bg-gray-900 px-2 py-1 text-xs text-gray-200 focus:outline-none focus:border-indigo-500";

const METHOD_LABEL: Record<Task["scoring_method"], string> = {
  exact_match: "exact match",
  label_match: "label match",
  embedding_similarity: "embedding similarity",
  llm_judge: "LLM judge",
  unit_tests: "unit tests",
};

export default function TasksPage() {
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [dataset, setDataset] = useState<string>("");
  const [category, setCategory] = useState("");
  const [tasks, setTasks] = useState<Task[] | null>(null);
  const [error, setError] = useState(false);
  const [open, setOpen] = useState<Set<string>>(new Set());

  useEffect(() => {
    api.datasets().then(setDatasets).catch(() => setError(true));
  }, []);

  useEffect(() => {
    setTasks(null);
    setCategory("");
    api.tasks(dataset === "" ? null : dataset).then(setTasks).catch(() => setError(true));
  }, [dataset]);

  const categories = useMemo(() => Array.from(new Set((tasks ?? []).map((t) => t.category))).sort(), [tasks]);
  const shown = (tasks ?? []).filter((t) => !category || t.category === category);

  const toggle = (id: string) =>
    setOpen((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold">Tasks</h2>
        <p className="text-sm text-gray-400 mt-1">
          The questions the models answer, with the reference answer and how each is scored. A
          reference with alternatives lists them separated by &quot;|&quot;; any one of them counts.
        </p>
      </div>

      <div className="flex flex-wrap items-center gap-4">
        <label className="flex items-center gap-2 text-xs text-gray-500">
          Dataset
          <select className={SELECT} value={dataset} onChange={(e) => setDataset(e.target.value)}>
            <option value="">All datasets</option>
            {datasets.map((d) => (
              <option key={d.name} value={d.name}>{d.name} ({d.n_tasks})</option>
            ))}
          </select>
        </label>
        <label className="flex items-center gap-2 text-xs text-gray-500">
          Category
          <select className={SELECT} value={category} onChange={(e) => setCategory(e.target.value)}>
            <option value="">All</option>
            {categories.map((c) => <option key={c} value={c}>{c}</option>)}
          </select>
        </label>
        <span className="text-xs text-gray-500">{shown.length} tasks</span>
      </div>

      {error && <p className="text-sm text-red-400">Could not load the tasks.</p>}
      {tasks === null && !error && <p className="text-sm text-gray-500">Loading…</p>}

      {tasks && (
        <div className="rounded-lg border border-gray-800 bg-gray-900 overflow-x-auto [container-type:inline-size]">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-gray-800 text-gray-400 text-xs uppercase tracking-wider">
                <th className="px-4 py-3 text-left">Task</th>
                <th className="px-4 py-3 text-left">Dataset</th>
                <th className="px-4 py-3 text-left">Category</th>
                <th className="px-4 py-3 text-left">Scoring</th>
                <th className="px-4 py-3 text-left">Prompt</th>
                <th className="px-4 py-3 text-left">Reference</th>
                <th className="px-4 py-3 text-right" title="Average score over all valid results of all runs, all models">Avg score</th>
              </tr>
            </thead>
            <tbody>
              {shown.map((t) => (
                <Fragment key={t.id}>
                  <tr onClick={() => toggle(t.id)} className="border-b border-gray-800 hover:bg-gray-800/50 cursor-pointer transition-colors">
                    <td className="px-4 py-3 font-mono text-xs text-gray-400">
                      <span className="mr-2 text-gray-600">{open.has(t.id) ? "▾" : "▸"}</span>{t.id}
                    </td>
                    <td className="px-4 py-3 text-gray-400">{t.dataset}</td>
                    <td className="px-4 py-3">
                      <span className="rounded-full px-2 py-0.5 text-xs bg-gray-800 text-gray-300">{t.category}</span>
                    </td>
                    <td className="px-4 py-3 text-gray-400 text-xs">{METHOD_LABEL[t.scoring_method]}</td>
                    <td className="px-4 py-3 text-gray-300" title={t.prompt}>
                      <div className="w-32 truncate xl:w-48">{t.prompt}</div>
                    </td>
                    <td className="px-4 py-3 text-gray-300" title={t.reference_answer}>
                      <div className="w-32 truncate xl:w-48">{t.reference_answer}</div>
                    </td>
                    <td className="px-4 py-3 text-right text-indigo-300">
                      {t.avg_score === null ? "–" : t.avg_score.toFixed(2)}
                      <span className="ml-1 text-xs text-gray-600">({t.n_valid})</span>
                    </td>
                  </tr>
                  {open.has(t.id) && (
                    <tr className="border-b border-gray-800">
                      <td colSpan={7} className="p-0">
                        <div className="sticky left-0 w-[100cqw] space-y-3 bg-gray-900/60 px-4 py-3">
                          <div>
                            <p className="text-xs uppercase tracking-wider text-gray-500 mb-1">Prompt</p>
                            <pre className="whitespace-pre-wrap break-words rounded-md bg-gray-950 border border-gray-800 p-3 text-xs text-gray-300">{t.prompt}</pre>
                          </div>
                          <div>
                            <p className="text-xs uppercase tracking-wider text-gray-500 mb-1">Reference answer</p>
                            <pre className="whitespace-pre-wrap break-words rounded-md bg-gray-950 border border-gray-800 p-3 text-xs text-gray-300">{t.reference_answer}</pre>
                          </div>
                          {t.tests && t.tests.length > 0 && (
                            <div>
                              <p className="text-xs uppercase tracking-wider text-gray-500 mb-1">Unit tests</p>
                              <pre className="whitespace-pre-wrap break-words rounded-md bg-gray-950 border border-gray-800 p-3 text-xs text-gray-300">{t.tests.join("\n")}</pre>
                            </div>
                          )}
                        </div>
                      </td>
                    </tr>
                  )}
                </Fragment>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
