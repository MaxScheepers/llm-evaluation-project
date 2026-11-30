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

- Runs tasks on local models (through Ollama) and cloud models (through Groq).
- Scores every answer from 0 to 5 with a method that fits the task (`exact_match`,
  `label_match`, `unit_tests`, `llm_judge`). A fifth method, `embedding_similarity`, is
  available but no current task uses it.
- Shows the results in a leaderboard, per dataset or as an "allrounder".
- Stores every run, so you can open any run later and read each answer and its score.

### Datasets

A dataset is one JSON file with tasks. Each task has a prompt, a reference answer, a
category and a scoring method. Adding a dataset means adding a file.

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

- **Short facts and labels** are checked by rules (`exact_match` for the `factual` tasks,
  `label_match` for `intent_classification`).
- **Code** is run against unit tests (`unit_tests`).
- **Everything else** is graded by a local judge model against the reference
  (`llm_judge`). This includes reasoning, policy questions, safety, tone and summaries.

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
   score and the judge's reasoning. Export the run as JSON or CSV.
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
| `exact_match` | Short facts | 5 if the reference appears in the answer, else 0. Alternatives are possible. |
| `label_match` | Classification | 5 if the whole answer is one allowed label, else 0. |
| `unit_tests` | Code | Passed tests / all tests × 5. |
| `llm_judge` | Open answers | Judge model rates the answer against the reference. |
| `embedding_similarity` | Text similarity (available, not used by the current datasets) | Similarity of sentence embeddings, scaled to 0–5. |

### LLM judge

A local model grades each answer for correctness, completeness and clarity (1–5 each).
The three grades are combined into one score. Correctness counts most, and an answer
with low correctness cannot get a high score just because it is complete or well written.
The judge prompt also tells the judge to give a low correctness score when the answer does
something the reference forbids, such as asking for a PIN.

By default the judge (`qwen2.5:7b`) is not one of the tested models, so no model grades
itself. A test checks this. The app stores
the three grades, the reasoning and the raw judge output. If the judge fails, the result
is marked as an error and left out of the statistics. It is never replaced by a guess.

### Code execution

Code from a model runs in a separate Python process with a timeout, a clean environment
and no input. This limits the damage from broken code, but it is not a full sandbox.

### Honest statistics

A higher score does not always mean a better model, especially with few tasks. The
leaderboard shows a 95% confidence interval for each score, calculated by resampling the
tasks within each category (bootstrap). Models are also compared task by task. Models that cannot be told
apart share a rank. With very few tasks, no interval is shown, and with fewer than 20
tasks it is marked as rough.

Consistency (how much a model's answers differ between repetitions) is shown from three
repetitions. It is not part of the score. With `temperature 0`, most models repeat
themselves, so it works as a check for determinism.

### Traceability

Every result stores a hash of its task, and the app marks results whose task was edited
later. Every run stores the scoring version and a hash of the judge prompt, which the run
page shows. Runs made with an older scoring version are left out of the leaderboards. A
changed judge prompt is not flagged automatically, so compare the hashes if you change it.

## Limitations and next steps

- **Small datasets.** With 60 tasks in total, a difference between two models can be
  noise. The confidence intervals show this, but they do not remove it.
- **Tasks are written by one person.** The reference answers for open tasks are my own
  view of a good answer. Other people might choose differently.
- **One judge model.** A small local judge can be wrong or biased, for example towards
  longer answers. A second judge or a human check would make the results stronger.
- **Fixed settings.** `temperature 0` makes runs repeatable, but it shows only the most
  likely answer of a model, not the range of answers it could give.
- **Small models and one machine.** Local models have 7–8B parameters and run on one
  laptop. Results may differ for larger models or other hardware.
- **Prompt wording.** A model's score also depends on how a task is worded. Each task is
  asked in one wording only.
- **Code safety.** The unit test runner is isolated but not a real sandbox. It is meant
  for trusted local use.
- **Single user.** One run at a time, one local database, no login.
- **Moving targets.** Cloud models change or are retired. Scores from older runs may not
  match newer ones, so a reset is sometimes needed.
- **Ideas for later:** more datasets (for example a German bank dataset), a second judge,
  more models, and a comparison of different prompt wordings.

## Getting started

See [local_setup.md](local_setup.md).
