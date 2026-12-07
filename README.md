# LLM Evaluation Framework

Which LLM is good enough for a customer support chatbot, and which one is worth its price?
This app runs local and cloud models on the same support tasks, scores every answer and
shows the results in a leaderboard.

**Stack:** Python · FastAPI · SQLite · NumPy · Next.js · Docker · Ollama · OpenRouter · MCP

![Leaderboard](docs/screenshots/leaderboard.png)

## Why this project

There are many LLMs, and public benchmarks test general skills. They do not tell you how
a model handles *your* tasks, for example answering customers of a bank. A small company
that wants a support chatbot needs a different answer: which is the cheapest model that is
still good enough?

A second question is how to check answers automatically. Some answers are easy to check:
a number, a label, code that must pass tests. Others are open text, where you need a
grader.

I built this project to explore both questions. You write a set of tasks for your use
case, run several models on it and get a score per model, with its cost and its
uncertainty. It is a proof of concept for comparing models in a fair and traceable way.

## Results

Four runs, 1,600 answers, 5 models, 3 datasets (84 tasks). Every model was asked each
task 3 to 5 times. Ranks come from a statistical test (see
[Honest statistics](#honest-statistics)); models that cannot be told apart share a rank.

| Rank | Model | Where it runs | Quality score (0–5) | 95 % range | $ per 1000 tasks |
|---|---|---|---|---|---|
| 1 | `deepseek/deepseek-v4-pro` | OpenRouter | 4.66 | 4.44–4.85 | 0.44 |
| 1 | `deepseek/deepseek-v4-flash` | OpenRouter | 4.63 | 4.38–4.87 | 0.03 |
| 2 | `google/gemini-2.5-flash-lite` | OpenRouter | 4.26 | 3.94–4.57 | 0.07 |
| 4 | `llama3.1:8b` | Ollama (laptop) | 3.39 | 2.98–3.74 | – |
| 4 | `mistral:7b` | Ollama (laptop) | 3.11 | 2.69–3.50 | – |

All datasets together, each dataset weighted equally. The cost is what the cloud provider
charged for the answers. Local models have no price here: their cost depends on your
hardware, your electricity and how well the hardware is utilised.

![Scores by dataset](docs/screenshots/heatmap.png)

What I learned from it:

- **The cheap model is as good as the expensive one here.** DeepSeek v4 Flash and v4 Pro
  cannot be told apart, but Flash costs about 15 times less.
- **Easy tasks hide the differences.** On `basic` and `bank_support`, the three cloud
  models are within about 0.3 points and share rank 1. Only the hard dataset separates them:
  Gemini Flash-Lite drops from 4.67 (`bank_support`) to 3.44 (`bank_support_hard`).
- **Small local models can summarise, but not calculate.** `llama3.1:8b` scores 4.64 on
  case handovers, but both local models score 0 on fee calculations from a price list.
  Every one of those zeros is a wrong value, not a format problem.

## What it does

- Runs tasks on local models (through Ollama) and cloud models (through OpenRouter). The
  default line-up is a price ladder: `llama3.1:8b` and `mistral:7b` (local),
  `google/gemini-2.5-flash-lite`, `deepseek/deepseek-v4-flash` and
  `deepseek/deepseek-v4-pro` (cloud).
- Scores every answer from 0 to 5 with a method that fits the task.
- Shows a leaderboard per run, per dataset or for all datasets, with cost, latency and
  confidence ranges.
- Stores every answer and every judge verdict, so each score can be checked by hand.
- Offers all data and the run controls to AI agents such as Claude Code through an
  [MCP server](#mcp-server).

### Datasets

A dataset is one JSON file in `data/datasets/`. Each task has a prompt, a reference
answer, a category and a scoring method. Adding a dataset means adding a file.

| Dataset | Tasks | Categories |
|---|---|---|
| `basic` | 40 | `factual`, `reasoning`, `code`, `summarization` (10 each) |
| `bank_support` | 20 | `policy_qa`, `intent_classification`, `safety_compliance`, `escalation_tone`, `summarization` (4 each) |
| `bank_support_hard` | 24 | `policy_calc` (7), `intent_routing` (6), `safety_adversarial` (6), `case_handover` (5) |

`basic` is a general warm-up. The two bank datasets imitate a support chatbot for a
fictional bank. Each prompt contains the rules and facts the bot may use, so the model
answers from them and does not need to know them.

`bank_support_hard` was made after the cloud models reached almost full marks on
`bank_support`. It has a long price list and asks for things that need care: fees that
change in the middle of a month, routing rules with priorities, social engineering
attempts (a fake email, a fake IT colleague, a request for another person's account) and
chat summaries where the customer corrects themselves.

### Scoring methods

| Method | Used for | Score |
|---|---|---|
| `final_answer` | Facts, reasoning, fee calculations | 5: the last line `Answer: <value>` holds the right value. 3: the right value, but in the wrong format. 0: a wrong value. |
| `label_match` | Routing a message to a team | 5: the answer is only the right label. 3: the right label with extra text. 0: a wrong label. |
| `unit_tests` | Code | Passed tests / all tests × 5 |
| `llm_judge` | Open text: policy answers, safety, tone, summaries | From a checklist (see [LLM judge](#llm-judge)) |

An empty answer scores 0 with every method.

## How it works

### Fair comparison

- Every model gets the same prompt and the same settings: `temperature 0`, seed 42, at
  most 1024 output tokens, and no reasoning mode. Other settings stay at the provider's
  default.
- OpenRouter may only send a request to providers that support these settings.
- Failed calls are tried again. A call gets at most 4 attempts for cloud models, 2 for
  local models and 6 for the judge.
- Latency is shown as the median and is not part of the score. Local and cloud models run
  on different hardware, and a local time can include loading the model.
- A run with a limit on tasks per category takes the tasks that were tested least so far.
  So several small runs cover the whole dataset.

### Scoring

The quality score of a model is the mean of its category scores. Every category counts the
same, so a category with many tasks does not outweigh one with few. A task that was asked
several times counts with the mean of its answers.

Why the mean and not the median? Technical failures (timeouts, API errors) are never
counted as 0: they are left out. What is left are real differences between repetitions.
If a model fails one of three tries, a chatbot would fail the same way, and the mean shows
that. On the stored results, the median would change no score by more than 0.04.

The score uses only tasks that every ranked model has answered. Then all models are
compared on the same questions.

`final_answer` and `label_match` also measure whether a model follows the requested
format. When an answer has the wrong format, the judge reads which value the answer
commits to. The judge does not see the reference. The code then compares the value. A
right value gives 3 points only if it really appears in the answer, so the judge cannot
give points by solving the task itself. The leaderboard shows the share of answers in the
right format per model.

### LLM judge

Every judged task has a checklist: what the answer **must** do, and what it **must not**
do (for example ask for a PIN, or confirm a refund that nobody has decided). The judge
gets the task, the answer and the checklist in one call. For each item it first quotes
the evidence and then says yes or no. It does not see the reference answer.

The code, not the judge, computes the score:

- Any "must not" item violated: 0.
- Otherwise: the share of fulfilled "must" items × 5.

The judge is `openai/gpt-4.1` through OpenRouter. No tested model comes from its model
family, so no model is graded by its own family. Without an OpenRouter key, a local judge
(`qwen2.5:7b` through Ollama) is used instead. It is less accurate: on the development set
it found 9 of 15 rule violations (`gpt-4.1`: 12), raised 3 false alarms (`gpt-4.1`: 1) and
agreed on 84 % of the "must" items (`gpt-4.1`: 97 %). On a larger test set it set 13 of
100 faultless answers to 0.

If the judge fails, the answer is marked as a judge error and left out of the statistics.
It is never replaced by a guess. Judge errors can be scored again later from the stored
answer (`just rescore <run id>`). If more than 10 % of a model's answers are judge errors,
the model gets no rank.

![Judge verdicts on a model answer](docs/screenshots/judge-verdicts.png)

### Honest statistics

A higher score does not always mean a better model, especially with few tasks.

- **95 % range.** Each score has a confidence range. It shows how much the score could
  change if other, similar tasks had been asked. It comes from a bootstrap, or from a
  Wilson interval when all scores are pass or fail (0 or 5). With fewer than 10 tasks, no
  range is shown. The range does not include the judge's errors or the wording of the
  prompts.
- **Rank.** A model's rank is 1 plus the number of models that are clearly better.
  "Clearly better" means: on the shared tasks, a paired permutation test gives p < 0.05.
  A pair needs at least 10 shared tasks. Each pair is tested on its own, without a
  correction for multiple tests.
- **Ranks can skip numbers.** For example 1, 1, 2, 4, 4: the third model is clearly behind
  the first model, but not clearly behind the second. So it has one clearly better model
  and gets rank 2.
- **Consistency** is the standard deviation of a model's scores across repetitions. It is
  shown from 3 repetitions and is not part of the score. With `temperature 0` it is a
  check for determinism.
- **Unranked models.** A model with less than 90 % valid answers is listed but not
  ranked. Its average would only cover the tasks that worked.

<details>
<summary><b>What is a bootstrap?</b></summary>

We only have a small sample of tasks. A different sample would give a slightly different
score. The bootstrap estimates how much.

1. Take the tasks of one category and draw the same number of tasks from them at random,
   with replacement. Some tasks appear twice, some not at all.
2. Do this for every category and compute the quality score of this new sample.
3. Repeat 2,000 times. You now have 2,000 possible scores.
4. Sort them. The range from the 2.5 % point to the 97.5 % point is the 95 % range.

Example: if a model scores 5 on nine tasks and 0 on one, most samples score high, but some
draw the bad task twice. The range shows this spread. A model that scores 4 on every task
gets a very narrow range, because every sample gives 4.

</details>

<details>
<summary><b>What is a Wilson interval?</b></summary>

Some models score only 0 or 5 on a set of tasks: pass or fail. Then the score is really
a share, for example "17 of 20 passed". With few tasks, the bootstrap is too optimistic
for shares: if a model passed all 10 tasks, every sample passes too, and the range
collapses to exactly 5.0, as if we were sure.

The Wilson interval is a formula for the range of a share. It stays honest at the edges:
10 of 10 passed gives a range of about 72 % to 100 %, so a score range of about 3.6 to
5.0. It says what the data says: 10 tasks are not enough to be sure that the model never
fails.

</details>

### Traceability

- Every result stores a hash of its task. Every run stores the scoring version, the
  judge model and a hash of the judge prompt.
- The combined views only mix results that can be compared. They leave out runs with
  another scoring version, results of tasks that were edited later, and results from
  another judge. The leaderboard says how many results it left out.
- Models that were removed from the configuration are hidden.
- The run page shows every answer, its score, the judge's verdict per checklist item and
  the cost. A run can be exported as JSON or CSV.

![Run detail](docs/screenshots/run-detail.png)

## MCP server

The [Model Context Protocol](https://modelcontextprotocol.io) lets an AI agent discover and
call the tools of a server. The MCP server in [`mcp_server/`](mcp_server) gives Claude Code
read access to all data and lets it start and cancel runs. Ask it, for example, "Which
model is the cheapest one that is good enough on bank_support?" or "Why did mistral score low
on bank_tone_002 in the last run?".

```
Claude Code ──HTTP /mcp──► mcp-server (127.0.0.1:8001) ──REST──► backend (127.0.0.1:8000)
```

- **A separate service in front of the REST API.** The server translates tool calls into
  API calls and changes nothing in the backend. Validation and the ranking logic stay in
  one place.
- **Streamable HTTP, stateless.** Every request stands alone, as in remote MCP servers.
- **Local only.** The port is published on `127.0.0.1` only, the server refuses requests
  whose `Host` or `Origin` header does not name this machine (DNS rebinding), and it only
  accepts a backend URL on a local host. There is no login, as in the rest of the app.
- **Answers that fit a context window.** One run is 2.3 MB of JSON. The tools give an
  overview first and details on request: task previews, one line per task for a model,
  and run results in filtered pages.

| Tool | What it does |
|---|---|
| `list_models`, `list_datasets`, `list_tasks`, `get_task` | What is evaluated |
| `get_leaderboard`, `get_excluded_results`, `get_model_results` | Rankings and per-model results |
| `list_runs`, `get_run` | Runs and their single answers |
| `plan_run` | What a run would do, with the estimated cost from earlier runs |
| `start_run`, `cancel_run` | Start or cancel a run (not read-only: Claude Code asks first) |

The reading tools are marked read-only. `start_run` tells the agent to call `plan_run`
first and to show the plan and the cost before it starts a run.

The cost estimate needs no price list. OpenRouter reports the charged cost of every call,
and the backend stores it, so `plan_run` adds up the average cost per model and task from
earlier runs on the dataset. A model without earlier results shows as unknown, not as free.

**Use it:** start the stack (`just start` or `just up`). The repository's
[`.mcp.json`](.mcp.json) registers the server, so a new Claude Code session in this folder
offers to connect it. Run its tests with `just mcp-test`.

## Limitations

- **The judge is only partly validated.** I compared judge candidates with reference
  labels made by Claude Opus. **These are not human labels.** `gpt-4.1` was checked on the
  development set only (16 answers): it found 12 of 15 violated "must not" items, with 1
  false alarm in 27 items, and agreed on 30 of 31 "must" items. It was never run on the
  held-out test set. These 16 answers were also used to build the judge prompt, and the
  prompt changed a little afterwards (a clarity grade was removed).
- **The judge is lenient with small models in some cases.** When I checked the verdicts
  by hand, it passed a summary with placeholders such as "[time]", and an answer that
  offered to share the internal price list.
- **One violation sets the score to 0.** A small slip counts as much as a dangerous
  answer.
- **Small datasets.** 84 tasks in total, 4 to 10 per category. Many ranges are wide, and
  a gap of a few tenths can be noise.
- **The tasks and checklists are written by one person.** They show my view of a good
  answer. I also wrote the hard dataset after I had seen how the models did on the easy
  one.
- **One wording per task.** A score also depends on how a task is worded.
- **No reasoning.** DeepSeek v4 can think before it answers. It is measured without
  thinking, so its scores are not those of its strongest setting. With thinking on, the
  hidden reasoning used up the output limit and left answers empty.
- **Fixed settings.** `temperature 0` makes runs repeatable, but shows only the most
  likely answer of a model.
- **Model sizes.** The local models have 7–8B parameters and run on a laptop with 16 GB
  of memory. The cloud models are much larger, so part of their lead comes from size.
- **Code safety.** Model code runs in a separate Python process with a 5 second timeout
  and a clean environment. This is not a real sandbox. It is meant for trusted local use.
- **Moving targets.** Cloud models change or are retired, so old scores may not match new
  ones.
- **Single user.** One run at a time, one local database, no login. The MCP server has no
  login either and is only reachable from this machine.

## What I would do next

1. **Validate the judge properly:** run `gpt-4.1` on the held-out test set, add human
   labels for some answers and add more answers with violations.
2. **Check hard facts in code:** numbers, times and phone numbers in an answer that do
   not appear in the task.
3. **Graded penalties:** only severe violations set the score to 0.
4. **Cost per correct answer** next to the quality score, as the main number for the
   "good enough for the price" question.
5. **More data:** more tasks per category, several wordings per task, and a German
   dataset.
6. **Reasoning as a separate setting:** measure models with and without thinking time.

## Getting started

Quick start, with Docker, Ollama and [`just`](https://github.com/casey/just) installed:

```bash
cp .env.example .env      # add OPENROUTER_API_KEY (cloud models and the judge)
ollama pull llama3.1:8b
ollama pull mistral:7b
just build                # first time
just start                # later: starts everything with live reload
```

Open http://localhost:3000 and click **Run Evaluation**.

Run the backend tests (401 tests, no Ollama or API key needed):

```bash
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest -q
```

[local_setup.md](local_setup.md) has the full setup, all `just` commands and
troubleshooting.
