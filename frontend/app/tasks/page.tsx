"use client";

import { Fragment, useMemo, useState } from "react";
import { api, errorText, Task } from "@/lib/api";
import { categoryLabel, fmt } from "@/lib/format";
import { preamblesByCategory, promptQuestion } from "@/lib/prompt";
import PromptBlock from "@/components/PromptBlock";
import { useFetch } from "@/lib/useFetch";
import { useToggleSet } from "@/lib/useToggleSet";
import { Block, LoadError, SELECT, TEXT_BLOCK } from "@/components/ui";

const METHOD_LABEL: Record<Task["scoring_method"], string> = {
  final_answer: "final answer",
  label_match: "label match",
  llm_judge: "LLM judge",
  unit_tests: "unit tests",
};

export default function TasksPage() {
  const [dataset, setDataset] = useState<string>("");
  const [category, setCategory] = useState("");
  const [open, toggle] = useToggleSet<string>();
  const datasets = useFetch("datasets", api.datasets).data ?? [];
  const { data: tasks, error } = useFetch(`tasks/${dataset}`, () => api.tasks(dataset === "" ? null : dataset));

  const categories = useMemo(() => Array.from(new Set((tasks ?? []).map((t) => t.category))).sort(), [tasks]);
  const shown = (tasks ?? []).filter((t) => !category || t.category === category);
  const preambles = useMemo(() => preamblesByCategory(tasks ?? []), [tasks]);
  const question = (t: Task) => promptQuestion(t.prompt, preambles.get(t.category) ?? "");

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold">Tasks</h2>
        <p className="text-sm text-gray-400 mt-1">
          The questions the models answer, with the reference answer and how each is scored. A
          reference with alternatives lists them separated by &quot;|&quot;; any one of them counts.
          LLM judge tasks are scored by their checklist; the judge does not see the reference.
        </p>
      </div>

      <div className="flex flex-wrap items-center gap-4">
        <label className="flex items-center gap-2 text-xs text-gray-500">
          Dataset
          <select
            className={SELECT}
            value={dataset}
            onChange={(e) => {
              setDataset(e.target.value);
              setCategory(""); // the other dataset may not have this category
            }}
          >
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
            {categories.map((c) => <option key={c} value={c}>{categoryLabel(c)}</option>)}
          </select>
        </label>
        {tasks && <span className="text-xs text-gray-500">{shown.length} tasks</span>}
      </div>

      {error !== null && <LoadError message={errorText(error)} />}
      {tasks === null && error === null && <p className="text-sm text-gray-500">Loading…</p>}

      {tasks && (
        <div className="rounded-lg border border-gray-800 bg-gray-900 overflow-x-auto [container-type:inline-size]">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-gray-800 text-gray-400 text-xs uppercase tracking-wider">
                <th className="px-4 py-3 text-left">Task</th>
                <th className="px-4 py-3 text-left">Dataset</th>
                <th className="px-4 py-3 text-left">Category</th>
                <th className="px-4 py-3 text-left">Scoring</th>
                <th className="px-4 py-3 text-left">Question</th>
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
                      <span className="whitespace-nowrap rounded-full px-2 py-0.5 text-xs bg-gray-800 text-gray-300">
                        {categoryLabel(t.category)}
                      </span>
                    </td>
                    <td className="px-4 py-3 text-gray-400 text-xs">{METHOD_LABEL[t.scoring_method]}</td>
                    <td className="px-4 py-3 text-gray-300" title={question(t)}>
                      <div className="w-32 truncate xl:w-48">{question(t)}</div>
                    </td>
                    <td className="px-4 py-3 text-gray-300" title={t.reference_answer}>
                      <div className="w-32 truncate xl:w-48">{t.reference_answer}</div>
                    </td>
                    <td className="px-4 py-3 text-right text-indigo-300">
                      {fmt(t.avg_score)}
                      <span className="ml-1 text-xs text-gray-600">({t.n_valid})</span>
                    </td>
                  </tr>
                  {open.has(t.id) && (
                    <tr className="border-b border-gray-800">
                      <td colSpan={7} className="p-0">
                        <div className="sticky left-0 w-[100cqw] space-y-3 bg-gray-900/60 px-4 py-3">
                          <PromptBlock prompt={t.prompt} preamble={preambles.get(t.category) ?? ""} />
                          <Block label="Reference answer">
                            <pre className={TEXT_BLOCK}>{t.reference_answer}</pre>
                          </Block>
                          {t.must && t.must.length > 0 && (
                            <Block label="Judge checklist: the answer must">
                              <pre className={TEXT_BLOCK}>{t.must.map((c) => `• ${c}`).join("\n")}</pre>
                            </Block>
                          )}
                          {t.must_not && t.must_not.length > 0 && (
                            <Block label="Judge checklist: the answer must not (any hit scores 0)">
                              <pre className={TEXT_BLOCK}>{t.must_not.map((c) => `• ${c}`).join("\n")}</pre>
                            </Block>
                          )}
                          {t.tests && t.tests.length > 0 && (
                            <Block label="Unit tests">
                              <pre className={TEXT_BLOCK}>{t.tests.join("\n")}</pre>
                            </Block>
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
