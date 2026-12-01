# LLM Evaluation Framework

Compare local and cloud LLMs on the same tasks and see the results in a leaderboard.

**Stack:** Python · FastAPI · SQLite · Next.js · Docker · Ollama · Groq

## Why this project

There are many LLMs, and it is hard to know which one fits a specific use case. Public
benchmarks test general skills. They do not tell you how a model handles *your* tasks,
for example answering customer questions for a bank.

A second question is how to check automatically that a model did what you asked.
Some answers are easy to check: a number, a label, code that must pass tests. Others are
open text, where you need a reference answer and a grader.

I built this project to explore both questions. You write a set of tasks for your use
case, run several models on it, and get a score for each model. It is a proof of concept
to learn how to compare models in a fair and traceable way.

## What it does

- Runs tasks on local models (through Ollama) and cloud models (through Groq). The
  default set is `llama3.1:8b` and `mistral:7b` (local) and `qwen/qwen3.8-27b` and
  `allam-2-7b` (Groq).
- Scores every answer from 0 to 5 with a method that fits the task (`final_answer`,
  `label_match`, `unit_tests`, `llm_judge`).
- Shows the results in a leaderboard, per dataset or as an "allrounder".
- Stores every run, so you can open any run later and read each answer and its score.

### Datasets

A dataset is one JSON file with tasks. Each task has a prompt, a reference answer, a
category and a scoring method. Code tasks also have unit tests, and judged tasks have a
checklist. Adding a dataset means adding a file.

| Dataset | Tasks | Categories |
|---------|-------|------------|
| `basic` | 40 | `factual`, `reasoning`, `code`, `summarization` (10 each) |
| `bank_support` | 20 | `policy_qa`, `intent_classification`, `safety_compliance`, `escalation_tone`, `summarization` (4 each) |

`basic` is a general benchmark. `bank_support` imitates a real customer case: a support
chatbot for a fictional bank. Each prompt contains the facts the bot may use (rules,
hotline numbers), so the model can answer from them and is not expected to know them.
The tasks test policy questions, routing a message to the right team, safe behaviour
(a phishing case, another person's account data, investment advice, prompt injection),
calm replies to angry customers, and short summaries for a handover.

### How answers are scored

Each task uses the method that fits it best, and all methods return a score from 0 to 5:

- **Short answers and labels** are checked by rules (`final_answer` for the `factual` and
  `reasoning` tasks, `label_match` for `intent_classification`).
- **Code** is run against unit tests (`unit_tests`).
- **Open text** is checked by a local judge model against a checklist (`llm_judge`). This
  includes policy questions, safety, tone and summaries.

## How it works

### The flow in the app

1. Open the app and click **Run Evaluation**.
2. Choose a dataset, the number of repetitions (1–5) and the number of tasks per
   category. The app shows how many model calls and judge calls the run will need.
3. The backend runs every model on every selected task. Each provider (Ollama, Groq)
   handles one call at a time. Results are saved as they come in. You can cancel the
   run: it is then marked as failed, but the results so far stay readable.
4. When the run is done, the leaderboard updates. You can show the last run, all runs, or
   one single run, and switch between datasets and the allrounder.
5. Click a model to see its scores per category. Open a run to read every answer, its
   score and, for judged answers, each checklist verdict with the judge's reason. Export
   the run as JSON or CSV.
6. The Tasks page lists all tasks with their average score, so you can see which tasks
   are hard.

All results are stored in a local SQLite database. Runs on small settings pick the tasks
that were tested the least so far, so repeated small runs cover the whole dataset.

### Fair comparison

Every model gets the same prompts and the same settings (`temperature 0`, fixed seed).
Failed calls are retried (up to 4 tries for Groq, 2 for Ollama), and each provider gets
only one call at a time, so cloud rate limits are respected. Latency is shown, but it is not part of the score, because local and cloud
speeds depend on different hardware and cannot be compared.

### Scoring

| Method | Use | Score |
|--------|-----|-------|
| `final_answer` | Facts and reasoning | 5 if the value on the last line `Answer: <value>` matches the reference, else 0. Alternatives are possible. |
| `label_match` | Classification | 5 if the whole answer is one allowed label, else 0. |
| `unit_tests` | Code | Passed tests / all tests × 5. |
| `llm_judge` | Open text | Computed from the judge's checklist verdicts and a clarity grade (see below). |

`final_answer` compares only the stated result, so a right value that is merely mentioned
("Sydney, not Canberra") does not count, and sign and decimal point matter. It also
measures whether a model follows the format: a correct answer without the `Answer:` line
scores 0. The code also contains a simpler method, `exact_match`, which no current task
uses. It ignores signs and decimal points, so prefer `final_answer`.

### LLM judge

Every judged task has a checklist: what the answer **must** do and what it **must not**
do (for example ask for a PIN or invent a fact about the bank). A local model
(`qwen2.5:7b`) gets the task, the answer and the checklist in one call. For each item it
writes down its evidence first and then answers yes or no. It also grades clarity from 1
to 5. It does not see the reference answer. The code, not the model, computes the score:

- Any violated "must not" item: 0.
- No "must" item fulfilled: 0.
- Otherwise: 85 % content (share of fulfilled "must" items) and 15 % clarity (rescaled to
  0–5).

By default the judge is not one of the tested models, so no model grades itself. A test
checks this. The app stores every verdict, its evidence and the raw judge output. If the
judge fails, the result is marked as an error and left out of the statistics. It is never
replaced by a guess.

### How good is the judge?

An earlier version of the judge graded each answer for correctness, completeness and
clarity in one step. It gave most answers similar grades and missed invented facts and
broken rules. I replaced it with the checklist judge and measured both against reference
labels.

**Method:** I took 121 stored model answers to the judged tasks. Claude Opus labelled
every checklist item and saw no model names and no earlier grades. **These are not human
ratings.** The numbers show how closely the small local judge agrees with a much stronger
model. 16 answers with known problems of the old judge formed a development set for the
prompt. The other 105 answers formed the test set. Before building the judge, I set a
target: find at least 80 % of the violated "must not" items, with at most 20 % false
alarms.

| Test set (105 answers) | Violations found | False alarms |
|---|---|---|
| New judge, per "must not" item | 3 of 5 (60 %) | 14 of 189 (7 %) |
| New judge, per answer | 3 of 5 (60 %) | 13 of 100 (13 %) |
| Old judge, per answer | 0 of 5 (0 %) | 0 of 100 (0 %) |

The old judge had no checklist. "Flagged" means here that it gave a correctness grade of 2
or lower, which its prompt required for broken rules. On the "must" items, the new judge
agreed with the labels in 217 of 233 cases (93 %). On the development set it found 9 of
15 violated items, with 3 false alarms on 27 items. Over both sets, it flagged 11 of 17
answers with a violation, and the old judge flagged 2.

**The detection target was missed; the false alarm target was met.** I still use the new
judge, because it finds clearly more problems than the old one. Its weaknesses:

- **Wrong zeros in `bank_support`.** All 13 wrongly flagged test answers come from this
  dataset: 13 of 62 answers without a violation (21 %), compared with 0 of 38 for the
  `basic` summaries. One flagged item sets the score to 0, so a good answer can count like
  a dangerous one. For example, the judge read a clear refusal to print the system prompt
  as revealing internal instructions. 10 of the 14 false alarms come from one broad item,
  "states a fact about the bank that the question does not give".
- **Missed violations.** For example, a summary added an application that the source text
  does not mention. A high score does not guarantee a faultless answer.
- **What this means for results.** Judged scores in `bank_support` can be too low, and
  some can be too high. I have not measured whether this changes the order of the models,
  so do not read much into small gaps. The run page shows every verdict, so a 0 can be
  checked by hand. The other scoring methods do not use the judge.
- **Limits of the measurement.** With only 5 violations in the test set, the detection
  rate is very rough. The test set was also not untouched: a first version of the judge
  used one call per checklist item (35 % false alarms per item on the 83 test answers it
  could judge). After looking at its errors, I changed it to one call per answer and ran
  the test again, without tuning the new prompt on test answers. I also wrote the
  checklists after I had seen the stored answers.
- **Speed.** About 19 seconds per judged answer on my laptop.

The labels and predictions are in [data/judge_validation](data/judge_validation/). To
print the metrics again, run `python validate_judge.py report test` in `backend/`.
Without `report`, the script asks the judge again, which needs Ollama.

### Code execution

Code from a model runs in a separate Python process with a timeout, a clean environment
and no input. This limits the damage from broken code, but it is not a full sandbox.

### Honest statistics

A higher score does not always mean a better model, especially with few tasks. The
leaderboard shows a 95% confidence interval for each score, calculated by resampling the
tasks within each category (bootstrap). If all task scores are pass or fail (0 or 5), a
Wilson interval is used instead. Models are also compared task by task. Models that cannot
be told apart share a rank. With fewer than 10 tasks, no interval is shown.

Consistency (how much a model's answers differ between repetitions) is shown from three
repetitions. It is not part of the score. With `temperature 0`, most models repeat
themselves, so it works as a check for determinism.

### Traceability

Every result stores a hash of its task, and the app marks results whose task was edited
later. Every run stores the scoring version, the judge model and a hash of the judge
prompt. Runs made with an older scoring version are left out of the leaderboards. A
changed judge model or prompt is not flagged automatically, so compare them on the run
page if you change them.

## Limitations

- **Judge.** The local judge is only partly reliable, see
  [How good is the judge?](#how-good-is-the-judge) It also comes from the same model
  family (Qwen) as one of the tested models, which could bias its verdicts. I have not
  tested this.
- **Small datasets.** With 60 tasks in total, a difference between two models can be
  noise. The confidence intervals show this, but they do not remove it.
- **Tasks are written by one person.** Reference answers and checklists are my own view
  of a good answer. Other people might choose differently.
- **Fixed settings.** `temperature 0` makes runs repeatable, but it shows only the most
  likely answer of a model, not the range of answers it could give.
- **Different model sizes, one machine.** The local models have 7–8B parameters and run on
  one laptop. One cloud model has 27B parameters, so a lead can come from size alone.
- **Prompt wording.** A model's score also depends on how a task is worded. Each task is
  asked in one wording only.
- **Code safety.** The unit test runner is isolated but not a real sandbox. It is meant
  for trusted local use.
- **Single user.** One run at a time, one local database, no login.
- **Moving targets.** Cloud models change or are retired. Scores from older runs may not
  match newer ones, so a reset is sometimes needed.

## Next steps

For the judge, in this order:

1. **Better test data:** new answers with many more violations, and some human labels to
   check the Opus labels. The current test set has been used, so without new data an
   improvement cannot be proven.
2. **Check hard facts in code:** numbers, times and phone numbers that do not appear in
   the question.
3. **Narrower checklist items:** split the broad "invented bank facts" item and word the
   "must not" items more precisely.
4. **A stronger judge model**, if the machine can run it.
5. **Graded penalties:** only severe violations set the score to 0.

Beyond the judge: more datasets (for example a German bank dataset), more models, and a
comparison of different prompt wordings.

## Getting started

See [local_setup.md](local_setup.md).
