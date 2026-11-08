# LLM Evaluation Framework

> Benchmark local and cloud LLMs against a fixed task set and compare them in a live leaderboard.

---

## Local Development Setup

### Prerequisites

Install the following tools before you start. Versions shown are the ones this project was built with.

| Tool | Install | Why |
|------|---------|-----|
| [Docker Desktop](https://www.docker.com/products/docker-desktop/) | Download from docker.com | Container runtime |
| [Homebrew](https://brew.sh) | `/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"` | Package manager for everything else |
| [Ollama](https://ollama.com) | `brew install ollama` | Runs local LLMs |
| [Node.js 20+](https://nodejs.org) | `brew install node` | Required only if running the frontend outside Docker |

---

### 1. Clone the repo

```bash
git clone git@github.com:MaxScheepers/llm-evaluation-project.git
cd llm-evaluation-project
```

---

### 2. Start Docker Desktop

Open the Docker Desktop app and wait until the status bar shows **"Engine running"**.

Verify it's working:

```bash
docker ps   # should return an empty table, no error
```

> If you see `Cannot connect to the Docker daemon`, Docker Desktop is not running — open the app first.

---

### 3. Set up API keys

Copy the example env file and fill in your keys:

```bash
cp .env.example .env
```

Open `.env` and add your keys:

```
GROQ_API_KEY=your_key_here
```

The key is optional. The evaluator skips Groq models if it is missing. The `llm_judge` scoring method uses a local Ollama model (`qwen2.5:7b`, override with `JUDGE_MODEL`). The judge model must not be one of the tested models. If the judge call fails there is no fallback: the result is stored with `status='judge_error'` and excluded from statistics.

Get a free key at:
- Groq: [console.groq.com](https://console.groq.com/keys)

---

### 4. Pull Ollama models

Ollama runs local LLMs on your machine. Start the Ollama server and pull the three models the evaluator expects:

```bash
ollama serve &   # start server in background (or in a separate terminal)

ollama pull llama3.1:8b
ollama pull mistral:7b
ollama pull qwen2.5:7b    # judge model, not tested itself
```

Each model is 4–5 GB. This only needs to happen once — they are cached on disk after the first pull.

> If you skip this step the evaluator simply logs a warning and skips the Ollama models. Cloud models (Groq) still work.

---

### 5. First build (takes ~10–15 min)

The first build is slow because `sentence-transformers` pulls PyTorch (~800 MB) and the `all-MiniLM-L6-v2` embedding model (~90 MB) into the image.

```bash
just build
```

You only need to rebuild when `backend/requirements.txt` changes. For all subsequent starts, see step 6.

Once the build is done you should see:

```
backend  | INFO:     Uvicorn running on http://0.0.0.0:8000
frontend | ▲ Next.js ready on http://localhost:3000
```

Open **http://localhost:3000** in your browser.

---

### 6. Day-to-day: start without rebuilding

After the first build, start the full stack with live-reload:

```bash
just start
```

This automatically starts Ollama and launches Tilt with both backend and frontend. Logs appear in http://localhost:10350 or in a second terminal:

```bash
just logs
```

Stop with `Ctrl+C`.

---

### Just commands

Install `just` first: `brew install just`

| Command | What it does |
|---------|-------------|
| `just start` | Start full stack with Tilt (live-reload, default dev workflow) |
| `just up` | Start stack in background (detached mode) |
| `just stop` | Stop the stack |
| `just build` | Rebuild images (use after `requirements.txt` changes) |
| `just rebuild` | Force rebuild from scratch without Docker cache |
| `just restart` | Restart backend only |
| `just logs` | Follow backend logs in this terminal |
| `just frontend` | Run Next.js dev server locally with hot-reload (backend must be running) |
| `just ps` | Show running containers |

---

### 7. Frontend hot-reload (faster iteration)

Running the frontend inside Docker (`npm run dev` in a container) works but does not support hot module replacement well. For active frontend development, run it directly on your machine instead:

```bash
# Terminal 1 — backend only
docker compose up backend

# Terminal 2 — frontend with hot-reload
cd frontend
npm install          # first time only
npm run dev
```

Frontend: **http://localhost:3000**
Backend API: **http://localhost:8000**
API docs (Swagger): **http://localhost:8000/docs**

---

### 8. Live-reload with Tilt (built into `just start`)

[Tilt](https://tilt.dev) watches for file changes and automatically syncs them into the running container — no rebuild needed for Python code changes. This is already integrated into `just start` — just run it and Tilt will launch automatically. View the web UI at http://localhost:10350.

---

### When to rebuild

| Situation | Command |
|-----------|---------|
| First time / after `requirements.txt` changes | `docker compose up --build` |
| Normal start (code only changed) | `docker compose up` |
| Restart only the backend | `docker compose restart backend` |
| Force rebuild without Docker cache | `docker compose build --no-cache backend` |

---

### Task datasets

Tasks live in `data/datasets/<name>.json`, one file per dataset; the file name is the dataset name. Every run uses exactly one dataset, chosen in the run dialog. The leaderboard shows one dataset, or the **allrounder** (all datasets, equal weight each).

- `basic`: general benchmark (factual, reasoning, code, summarization).
- `bank_support`: a customer-support chatbot for a fictional bank (policy questions answered from a given knowledge base, ticket routing, safety and compliance, escalation and tone, handover summaries).

A task has `id`, `category`, `prompt`, `reference_answer` and `scoring_method` (`exact_match`, `embedding_similarity` or `llm_judge`). Task ids must be unique across all datasets. With `exact_match`, the reference may list alternatives separated by `|` (e.g. `8|eight`). If you change a task after runs exist, old results stay in the database (they are marked "task changed"); reset the results to start clean.

### Troubleshooting

**`Cannot connect to the Docker daemon`**
Docker Desktop is not running. Open the app and wait for "Engine running".

**Backend starts but Ollama models show no results**
Ollama is not running or models are not pulled. Run `ollama serve` and check `ollama list`.

**`GROQ_API_KEY not set` in backend logs**
The `.env` file is missing or the key is empty. Check step 3.

**Port 8000 or 3000 already in use**
Another process is using the port. Find and stop it: `lsof -i :8000` or `lsof -i :3000`.
