import { FailureType, JudgeFields, ResultStatus, UnitTestCase } from "@/lib/api";
import { fmt, fmtUsd } from "@/lib/format";
import { Block, TEXT_BLOCK } from "@/components/ui";
import AnswerText from "@/components/AnswerText";
import PromptBlock from "@/components/PromptBlock";

/** What both the model page and the run page need to show one result in full. */
export interface ResultLike extends JudgeFields {
  run_id?: number;
  run_index: number;
  prompt: string;
  reference_answer: string;
  model_answer: string | null;
  quality_score: number | null;
  latency_ms: number | null;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  cost_usd: number | null;
  judge_cost_usd: number | null;
  status: ResultStatus;
  error_message: string | null;
  task_changed: boolean;
  finish_reason: string | null;
  score_note: string | null;
  failure_type: FailureType | null;
  unit_tests: UnitTestCase[] | null;
}

const FAILURE_LABEL: Record<FailureType, string> = {
  missing_line: "no answer line",
  extra_text: "more than the value alone",
  wrong_value: "wrong value",
  empty_answer: "empty answer",
};

export const STATUS_STYLE: Record<ResultStatus, string> = {
  ok: "bg-emerald-900/50 text-emerald-400",
  error: "bg-red-900/50 text-red-400",
  judge_error: "bg-amber-900/50 text-amber-400",
};

/** One result in full: question, reference, answer, score, judge verdict, errors. */
export default function ResultCard({
  r,
  showPrompt = true,
  preamble = "",
}: {
  r: ResultLike;
  showPrompt?: boolean;
  /** Start the prompt shares with its category; shown collapsed. */
  preamble?: string;
}) {
  const hasJudge = r.judge_model !== null || r.judge_raw !== null;
  return (
    <div className="space-y-3 px-4 py-3 bg-gray-900/60">
      {r.task_changed && (
        <p className="text-xs text-amber-400">
          The task was edited after this result was made. Prompt and reference below are the current ones.
        </p>
      )}
      {showPrompt && <PromptBlock prompt={r.prompt} preamble={preamble} />}
      <Block label={r.judge_checks ? "Reference (not shown to the judge, which uses the checklist)" : "Reference"}>
        <pre className={TEXT_BLOCK}>{r.reference_answer}</pre>
      </Block>
      <Block label="Model answer">
        {r.finish_reason === "length" && (
          <p className="mb-1 text-xs text-amber-400">Cut off: the answer reached the output limit.</p>
        )}
        {r.model_answer === null ? (
          <p className="text-xs text-gray-500">No answer (the model call failed).</p>
        ) : (
          <AnswerText text={r.model_answer} />
        )}
      </Block>

      <div className="flex flex-wrap gap-x-6 gap-y-1 text-xs text-gray-400">
        <span>Score: <span className="text-indigo-300">{fmt(r.quality_score)}</span></span>
        <span>Latency: {r.latency_ms === null ? "–" : `${r.latency_ms.toFixed(0)} ms`}</span>
        <span>Repetition: {r.run_index + 1}</span>
        {r.prompt_tokens !== null && r.completion_tokens !== null && (
          <span>Tokens: {r.prompt_tokens} in, {r.completion_tokens} out</span>
        )}
        {r.cost_usd !== null && <span>Cost: {fmtUsd(r.cost_usd)}</span>}
        {r.judge_cost_usd !== null && <span>Judge cost: {fmtUsd(r.judge_cost_usd)}</span>}
        {r.run_id !== undefined && <span>Run: #{r.run_id}</span>}
      </div>

      {r.unit_tests && (
        <Block label={`Unit tests (${r.unit_tests.filter((c) => c.passed).length}/${r.unit_tests.length} passed)`}>
          <ul className={`${TEXT_BLOCK} space-y-1 font-mono`}>
            {r.unit_tests.map((c, i) => (
              <li key={i} className="flex gap-2">
                <span className={c.passed ? "text-emerald-400" : "text-red-400"} aria-hidden="true">
                  {c.passed ? "✓" : "✗"}
                </span>
                <span className="min-w-0">
                  <span className="sr-only">{c.passed ? "Passed: " : "Failed: "}</span>
                  {c.test}
                  {c.error && <span className="block text-red-300">{c.error}</span>}
                </span>
              </li>
            ))}
          </ul>
        </Block>
      )}

      {/* The unit test list already says what the note of such a result says. */}
      {r.score_note && !r.unit_tests && (
        <Block label={`Scoring note${r.failure_type ? ` (${FAILURE_LABEL[r.failure_type]})` : ""}`}>
          <pre className={TEXT_BLOCK}>{r.score_note}</pre>
        </Block>
      )}

      {/* Results made before score_note existed hold their note here, with status "ok". */}
      {r.error_message && (
        <Block label={r.status === "ok" ? "Scoring note" : "Error"}>
          <pre className={`${TEXT_BLOCK} ${r.status === "ok" ? "" : "text-red-300"}`}>{r.error_message}</pre>
        </Block>
      )}

      {hasJudge && (
        <Block label={`Judge${r.judge_model ? ` (${r.judge_model})` : ""}`}>
          <div className="space-y-2">
            {!r.judge_checks && r.judge_model !== null && r.status === "ok" && (
              <p className="text-xs text-gray-400">The answer missed the format, so the judge read which value it commits to.</p>
            )}
            {r.judge_checks && (
              <ul className={`${TEXT_BLOCK} space-y-2`}>
                {r.judge_checks.map((c, i) => (
                  <li key={i} className="flex gap-2">
                    <span className={c.passed ? "text-emerald-400" : "text-red-400"} aria-hidden="true">
                      {c.passed ? "✓" : "✗"}
                    </span>
                    <span className="min-w-0">
                      <span className="sr-only">{c.passed ? "Passed: " : "Failed: "}</span>
                      <span className="text-gray-500">{c.kind === "must" ? "Must: " : "Must not: "}</span>
                      {c.criterion}
                      {c.evidence && <span className="block text-gray-500">Judge: {c.evidence}</span>}
                    </span>
                  </li>
                ))}
              </ul>
            )}
            {/* For checklist results the list above already names the failed items. */}
            {r.judge_reasoning && !r.judge_checks && <pre className={TEXT_BLOCK}>{r.judge_reasoning}</pre>}
            {r.judge_raw && (
              <details>
                <summary className="cursor-pointer text-xs text-gray-500">Raw judge output</summary>
                <pre className={`${TEXT_BLOCK} mt-1`}>{r.judge_raw}</pre>
              </details>
            )}
          </div>
        </Block>
      )}
    </div>
  );
}
