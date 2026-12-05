"""
Measure the judge against reference labels.

    python validate_judge.py dev     # the answers used while the judge was built
    python validate_judge.py test    # answers held out from prompt tuning (see below)
    python validate_judge.py report test   # print the metrics of a saved result

The judge is the one set in config.py. To try a cloud judge without touching the saved
local results, set it in the environment; its predictions go to their own file
(predictions_<split>__<model>.json):

    JUDGE_PROVIDER=openrouter JUDGE_MODEL=openai/gpt-4.1 python validate_judge.py dev

data/judge_validation/items.json holds stored model answers to the judged tasks. The
reference labels were made by Claude Opus, which saw only task, answer and checklist (no
model names, no earlier grades). They are NOT human ratings: the result says how closely
the local judge agrees with a much stronger model, not how often it is right.
The checklists were written after the stored answers had been reviewed.

History: the first judge made one call per checklist item (predictions_*_one_call_per_item
.json; 22 of its test answers failed because Ollama was not reachable). After its test
errors had been looked at, the judge was changed to one call per answer. The test set was
therefore not untouched for the current judge (predictions_*.json), although its prompt
was not tuned on it. The test set also holds very few violations, so the detection rate
on it is rough.

Needs a running Ollama with the judge model. Predictions are saved next to the items.
"""

import asyncio
import json
import re
import sys
import time
from pathlib import Path

from config import JUDGE_MODEL, JUDGE_PROVIDER
from scoring.llm_judge import JUDGE_PROMPT_HASH, JudgeError, judge, judge_checks

FOLDER = Path(__file__).resolve().parent.parent / "data" / "judge_validation"
# The old judge had no per-item verdicts. Its prompt capped correctness at 2 for a broken
# rule or an invented fact, so this counts as its "violation" flag.
OLD_FLAG_AT_MOST = 2.0


async def predict(items: list[dict]) -> dict:
    predictions = {}
    started = time.perf_counter()
    for number, item in enumerate(items, 1):
        rubric = {"must": item["must"], "must_not": item["must_not"]}
        try:
            result = await judge(item["question"], rubric, item["answer"])
        except JudgeError as exc:
            predictions[item["id"]] = {"error": str(exc)}
        else:
            predictions[item["id"]] = {
                "score": result.score, "clarity": result.clarity, "checks": judge_checks(result.raw),
            }
        print(f"{number}/{len(items)}  {time.perf_counter() - started:.0f}s", flush=True)
    return {
        "judge_provider": JUDGE_PROVIDER,
        "judge_model": JUDGE_MODEL,
        "judge_prompt_hash": JUDGE_PROMPT_HASH,
        "seconds_per_answer": round((time.perf_counter() - started) / len(items), 1),
        "predictions": predictions,
    }


def _rate(hits: int, total: int) -> str:
    return f"{hits}/{total} ({hits / total:.0%})" if total else "0/0"


def _detection(pairs: list[tuple[bool, bool]]) -> str:
    """pairs of (labelled violation, flagged by the judge)."""
    found = [flag for label, flag in pairs if label]
    alarms = [flag for label, flag in pairs if not label]
    return f"found {_rate(sum(found), len(found))}, false alarms {_rate(sum(alarms), len(alarms))}"


def report(items: list[dict], result: dict) -> None:
    per_item, new_answers, old_answers, must = [], [], [], []
    errors = 0
    for item in items:
        prediction = result["predictions"][item["id"]]
        if "error" in prediction:
            errors += 1
            continue
        passed = {kind: [c["passed"] for c in prediction["checks"] if c["kind"] == kind]
                  for kind in ("must", "must_not")}
        per_item += [(label, not ok) for label, ok in zip(item["label"]["must_not"], passed["must_not"])]
        must += [label == ok for label, ok in zip(item["label"]["must"], passed["must"])]
        violated = any(item["label"]["must_not"])
        new_answers.append((violated, not all(passed["must_not"])))
        if item["old_judge"]["correctness"] is not None:
            old_answers.append((violated, item["old_judge"]["correctness"] <= OLD_FLAG_AT_MOST))
    print(f"judge {result.get('judge_provider', 'unknown')}:{result.get('judge_model', 'unknown')}")
    print(f"prompt {result['judge_prompt_hash']}, {result['seconds_per_answer']}s per answer, "
          f"{len(items)} answers, {errors} judge errors")
    print(f"new judge, per must_not item:  {_detection(per_item)}")
    print(f"new judge, per answer:         {_detection(new_answers)}")
    print(f"old judge, per answer:         {_detection(old_answers)}")
    print(f"new judge, must items agreeing with the labels: {_rate(sum(must), len(must))}")


def _suffix() -> str:
    """File name part of the judge: empty for the local judge of the README, so that its
    saved predictions are never overwritten by a trial of another judge."""
    if JUDGE_PROVIDER == "ollama":
        return ""
    return "__" + re.sub(r"[^A-Za-z0-9.]+", "-", JUDGE_MODEL)


def main() -> None:
    args = sys.argv[1:]
    only_report = args[:1] == ["report"]
    split = args[-1] if args else ""
    if split not in ("dev", "test"):
        sys.exit(__doc__)
    items = json.loads((FOLDER / "items.json").read_text(encoding="utf-8"))
    items = [i for i in items if i["split"] == split]
    target = FOLDER / f"predictions_{split}{_suffix()}.json"
    if only_report:
        result = json.loads(target.read_text(encoding="utf-8"))
    else:
        result = asyncio.run(predict(items))
        target.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    report(items, result)


if __name__ == "__main__":
    main()
