# Local setup

How to run the LLM Evaluation Framework on your own machine.

The stack has four parts:

| Part | What it is | Where it runs | URL |
|------|-----------|---------------|-----|
| Frontend | Next.js app (leaderboard, runs, tasks) | Docker container | http://localhost:3000 |
| Backend | FastAPI app and SQLite database | Docker container | http://localhost:8000 |
| MCP server | Tools for Claude Code and other MCP clients ([`mcp_server/`](mcp_server), registered in [`.mcp.json`](.mcp.json)) | Docker container | http://127.0.0.1:8001/mcp |
| Ollama | Runs the local models and the judge model | Directly on your machine | http://localhost:11434 |

Cloud models (OpenRouter) are optional. Everything else runs locally.

> **Platform:** The setup is written and tested on macOS. On Linux, start Docker yourself (`just start`
> uses `open -a Docker` only when Docker is not running). The container reaches Ollama through
> `host.docker.internal`, which `docker-compose.yml` also defines for Linux. There Ollama listens on
> `127.0.0.1` only, so the container cannot reach it by default: start it with
> `OLLAMA_HOST=172.17.0.1 ollama serve` (the address of the Docker bridge; check yours with
> `ip addr show docker0`) and set `OLLAMA_HOST` the same way for `ollama pull`. Linux is untested.

---

## 1. Prerequisites

| Tool | Install | Needed for |
|------|---------|------------|
| [Docker Desktop](https://www.docker.com/products/docker-desktop/) | Download from docker.com | Backend and frontend containers |
| [Ollama](https://ollama.com) | `brew install ollama` | Local models and the judge |
| [just](https://github.com/casey/just) | `brew install just` | Short commands (`just start`, ...) |
| [Tilt](https://tilt.dev) | `brew install tilt` | Live reload, used by `just start` |
| Python 3.11 | `brew install python@3.11` | Running the tests only |
| Node.js 20+ | `brew install node` | Only for running the frontend outside Docker (`just frontend`) |

[Homebrew](https://brew.sh) is the easiest way to install these on macOS.

Local models are large (4–5 GB each) and run next to the judge model. Keep enough free disk space
and RAM. The project was developed on a machine with 16 GB of RAM.

---

## 2. Clone the repository

```bash
git clone https://github.com/MaxScheepers/llm-evaluation-project.git
cd llm-evaluation-project
```

---

## 3. Configure the environment

```bash
cp .env.example .env
```

Open `.env` and set your keys:

| Variable | Required | Meaning |
|----------|----------|---------|
| `OPENROUTER_API_KEY` | No | Enables the cloud models (and a cloud judge) through [OpenRouter](https://openrouter.ai/keys). Without it, they are skipped and only the local models run. OpenRouter is pay-as-you-go: set a credit limit on the key in its dashboard. |
| `OLLAMA_BASE_URL` | No | Only if Ollama runs on another host or port. Inside Docker this value is ignored: `docker-compose.yml` sets `OLLAMA_BASE_URL` to `http://host.docker.internal:11434` itself, and that setting wins. To change it for the containers, edit `docker-compose.yml`. |
| `JUDGE_PROVIDER` | No | Where the judge runs: `openrouter` or `ollama`. Default: `openrouter` when `OPENROUTER_API_KEY` is set, else `ollama` as a fallback. The local judge is less accurate and much slower, so use it only without a key. |
| `JUDGE_MODEL` | No | The model that grades answers. Default: `qwen2.5:7b` for `ollama`, `openai/gpt-4.1` for `openrouter`. Use a model from a family that is not tested, and not a tested model itself: the app does not check this. After a change, "Last Run" and "All Datasets" leave out judged results of the previous judge. |

The file `.env` is listed in `.gitignore`. Never commit it.

---

## 4. Pull the Ollama models

```bash
ollama serve &            # skip if Ollama is already running

ollama pull llama3.1:8b   # tested model
ollama pull mistral:7b    # tested model
ollama pull qwen2.5:7b    # only for the local judge (fallback without an OpenRouter key)
```

You only need to do this once. Ollama keeps the models on disk.

Which models are tested:

| Model | Provider | Needs |
|-------|----------|-------|
| `llama3.1:8b` | Ollama (local) | `ollama pull` |
| `mistral:7b` | Ollama (local) | `ollama pull` |
| `google/gemini-2.5-flash-lite` | OpenRouter (cloud) | `OPENROUTER_API_KEY` |
| `deepseek/deepseek-v4-flash` | OpenRouter (cloud) | `OPENROUTER_API_KEY` |
| `deepseek/deepseek-v4-pro` | OpenRouter (cloud) | `OPENROUTER_API_KEY` |

The model list is defined in `backend/config.py` (`OLLAMA_MODELS` and `OPENROUTER_MODELS`), next to the
other backend settings. Providers retire models from time to time, so check the IDs against
[OpenRouter's model list](https://openrouter.ai/api/v1/models) if a cloud model fails. Take models that
accept `temperature` and `seed`: reasoning models do not, and their thinking tokens use up the output
limit. Requests ask OpenRouter to route only to providers that honour every parameter.
Only the models in this list appear in the app. A model removed from it keeps its results in the
database, but the leaderboard, the model pages and the task averages leave it out from the next
backend start on; adding it back shows it again.

> If an Ollama model is missing, the run does not skip it. Each task of that model is stored as an
> error and does not count in the statistics. Pull the models first.

---

## 5. First build

```bash
just build
```

This is `docker compose up --build`. The first build takes longer, because it downloads the base
images and installs all dependencies. Later builds reuse Docker's cache.

When both containers are up, open **http://localhost:3000**. Both ports are bound to `127.0.0.1`: the
app has no login and is reachable from your own machine only.

You only need to rebuild when the backend's dependencies change (`backend/requirements.txt`,
`backend/constraints.txt` or `backend/Dockerfile`): use `just build`, or `just rebuild` to ignore the
cache. `constraints.txt` pins the indirect dependencies; its header says how to update it.

---

## 6. Daily use

```bash
just start
```

This command:

1. Starts Docker Desktop if it is not running (waits up to 2 minutes).
2. Starts Ollama if it is not running.
3. Runs `tilt up`, which starts backend and frontend and syncs code changes into the running
   containers (live reload, no rebuild).

| Address | What |
|---------|------|
| http://localhost:3000 | Frontend |
| http://localhost:8000/docs | API documentation (Swagger) |
| http://localhost:8000/health | Health check |
| http://127.0.0.1:8001/mcp | MCP server for Claude Code (not a web page; [`.mcp.json`](.mcp.json) registers it) |
| http://localhost:10350 | Tilt dashboard with logs |

Stop everything with `Ctrl+C` in the terminal, then run `just stop` to remove the containers.

### All `just` commands

| Command | What it does |
|---------|--------------|
| `just start` | Starts the full stack with Tilt (default workflow) |
| `just up` | Starts Ollama and the stack in the background, without Tilt |
| `just stop` | Stops and removes the containers (`docker compose down`) |
| `just build` | Builds the images and starts the stack in the foreground |
| `just rebuild` | Builds the images without Docker's cache |
| `just restart` | Restarts only the backend container |
| `just logs` | Follows the backend logs |
| `just frontend` | Stops the frontend container and runs the frontend on your machine with hot reload (`npm ci` and `npm run dev`) |
| `just mcp-test` | Runs the lint and tests of the MCP server on your machine |
| `just ps` | Shows the running containers |
| `just rescore <run id>` | Scores the judge errors of a run again from the stored answers (only the judge is called) |

Run `just` without arguments to list them.

### Frontend outside Docker

For active frontend work, hot reload is faster on the host than in a container:

```bash
just up         # backend (and the Docker frontend) in the background
just frontend   # separate terminal: Next.js dev server
```

Both frontends use port 3000, so `just frontend` stops the Docker one first. Use `just up` for this
workflow, not `just start`: Tilt manages the Docker frontend and would fight you.
The frontend talks to the backend at `http://localhost:8000` (`NEXT_PUBLIC_API_URL`).

---

## 7. Run an evaluation

1. Open http://localhost:3000 and click **Run Evaluation**.
2. Choose a **dataset**. There is no default.
3. Set **Repetitions** (1–5) and **Tasks per category** (1–10).
4. Check the estimate (number of model calls and judge calls) and click **Start Run**.

Notes:

- A start with few repetitions and tasks is quick. Try 1 repetition and 2 tasks first.
- Judged tasks take the longest. The cloud judge needs about 2 seconds per answer, the local judge
  about 19 seconds on the machine used for development. Keep the computer awake during a long run.
- All models run with temperature 0, a fixed seed, at most 1024 output tokens and no reasoning
  (`GENERATION_CONFIG` in `backend/config.py`), so repetitions mostly repeat the same answer. From 3 repetitions the UI shows consistency (the spread across repetitions) as a determinism
  check. It never changes the score.
- With fewer tasks per category than the dataset has, each run picks the tasks that have been
  evaluated in the fewest completed runs of that dataset, so repeated small runs rotate through it.
- Only one run can be active at a time. You can cancel a running evaluation in the UI.
- A cloud judge runs at most 2 calls at a time and retries rate limits (HTTP 429) for about a
  minute. At the end of a run the judge scores the answers it failed on once more, from the stored
  answers; no model is called again. For an older run use `just rescore <run id>`.
- Results are stored in `results/eval.db` (SQLite). The folder is mounted into the container, so the
  data survives rebuilds. The file is not tracked by git. The UI cannot delete results; to start
  over, stop the stack (`just stop`) and remove `results/eval.db`. The backend creates a new, empty
  file on its next start.

---

## 8. Task datasets

Tasks live in `data/datasets/<name>.json`. The file name is the dataset name. Each run uses exactly
one dataset. The leaderboard shows one dataset, or the **allrounder** (all datasets, equal weight each).

| Dataset | Tasks | Content |
|---------|-------|---------|
| `basic` | 40 | General benchmark: factual, reasoning, code (checked by running unit tests), summarization |
| `bank_support` | 20 | Support chatbot of a fictional bank: policy questions, ticket routing, safety and compliance, escalation and tone, handover summaries |

A task is a JSON object:

| Field | Meaning |
|-------|---------|
| `id` | Unique across **all** datasets |
| `category` | Used to group tasks and to limit tasks per category |
| `prompt` | Sent to the model unchanged |
| `reference_answer` | What a correct answer looks like |
| `scoring_method` | One of the four methods below |
| `tests` | Only for `unit_tests`: a non-empty list of `assert` statements (strings) |
| `must` | Only for `llm_judge`: a non-empty list of things the answer has to do (strings) |
| `must_not` | Only for `llm_judge`, optional: a list of things the answer must not do (strings) |

Scoring methods (all give a score from 0 to 5):

| Method | How it scores |
|--------|---------------|
| `final_answer` | The last line of the answer must be `Answer: <value>` (ask for it in the prompt). 5 if the value equals the reference, else 0. Numbers are compared as numbers (`4` equals `4.00`, sign and decimal point count). Alternatives with `\|` (for example `8\|eight`). |
| `label_match` | 5 only if the whole answer is one of the allowed labels (`\|`-separated), else 0. For classification. |
| `llm_judge` | A judge model (local on Ollama or in the cloud on OpenRouter) checks the `must` and `must_not` items in one call; the code computes the score (see the [README](README.md#llm-judge)). It does not see the reference answer. |
| `unit_tests` | For code tasks: the model's code runs against the task's `tests`. Score = passed asserts / total × 5. It runs in a separate Python process (isolated mode, empty environment, 5 s timeout). This limits damage from broken code but is not a full sandbox. |

An empty answer scores 0 with every method and every provider. Other failed model calls (timeouts,
provider errors after all retries) are stored as errors and do not count for that model.

The backend reads the dataset files on every request and syncs them into the database at startup. If
a file is invalid (missing key, unknown `scoring_method`, duplicate id, `label_match` without a
label, `unit_tests` without a valid `tests` list, `llm_judge` without a valid checklist), the backend
does not start up and logs the reason.

If you edit or remove a task after runs exist, the old results stay in the database. "Last Run" and
"All Datasets" leave them out, and a single run still shows them. The database learns about a changed
dataset when the backend starts or a run starts, so restart the backend (`just restart`) after an
edit.

If the judge cannot produce a valid score, the result is stored with `status='judge_error'` and
excluded from the statistics. There is no fallback.

---

## 9. Run the tests

The tests run on your machine, not in Docker. Use a virtual environment:

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest -q
```

`requirements-dev.txt` includes `requirements.txt`. The tests need no Ollama and no API key.

To compare the judge with the reference labels in `data/judge_validation/` (see the
[README](README.md#limitations)), stay in `backend/`:

```bash
python validate_judge.py report test   # metrics of the saved predictions
python validate_judge.py test          # ask the judge again: needs the judge (Ollama, or OpenRouter with JUDGE_PROVIDER=openrouter)
```

The second command overwrites the saved predictions.

The MCP server has its own tests and virtual environment: run `just mcp-test`, or by hand:

```bash
cd mcp_server
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

---

## Troubleshooting

**`Cannot connect to the Docker daemon`**
Docker Desktop is not running. Open the app and wait for "Engine running", or use `just start`.

**`tilt: command not found` or `just: command not found`**
Install them: `brew install tilt just`.

**Results of an Ollama model show errors**
Ollama is not running or the model is not pulled. Check `ollama list` and `ollama serve`. From the
container side, check that `http://host.docker.internal:11434` is reachable.

**Cloud models do not take part in a run**
`OPENROUTER_API_KEY` is missing or empty in `.env`, so they are left out of the estimate and the leaderboard. Restart the stack after changing `.env`
(`just stop`, then `just start`).

**All judged tasks end as `judge_error`**
The judge model is not available. For a local judge, run `ollama pull qwen2.5:7b` (or the model you set in `JUDGE_MODEL`). For a cloud judge, check `OPENROUTER_API_KEY`, the credit balance and the model ID.

**Backend does not start after editing a dataset**
Read the backend log (`just logs`). For a missing key, duplicate id or similar, the message names the
dataset and the task. For broken JSON it shows the parse error with its position. The container
restarts automatically (`restart: unless-stopped`), so the error repeats until you fix the file.

**Port 8000, 3000 or 10350 is already in use**
Find the process with `lsof -i :8000` (or `:3000`, `:10350`) and stop it.
