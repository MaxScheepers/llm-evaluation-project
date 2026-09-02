# LLM Evaluation Framework

> Benchmark local and cloud LLMs against a fixed task set and compare them in a live leaderboard.

---

## Local Development Setup

### Prerequisites

Install the following tools before you start. Versions shown are the ones this project was built with.

| Tool | Install | Why |
|------|---------|-----|
| [Homebrew](https://brew.sh) | `/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"` | Package manager for everything else |
| [Colima](https://github.com/abiosoft/colima) | `brew install colima` | Runs Docker on macOS without Docker Desktop |
| [Docker CLI](https://docs.docker.com/engine/install/) | `brew install docker docker-compose` | Container runtime (Colima provides the engine) |
| [Ollama](https://ollama.com) | `brew install ollama` | Runs local LLMs |
| [Node.js 20+](https://nodejs.org) | `brew install node` | Required only if running the frontend outside Docker |

---

### 1. Clone the repo

```bash
git clone git@github.com:MaxScheepers/llm-evaluation-project.git
cd llm-evaluation-project
```

---

### 2. Start Colima (Docker runtime)

Colima is a lightweight Docker runtime for macOS. You need to start it once per machine boot — it replaces Docker Desktop.

```bash
colima start
```

Verify Docker is working:

```bash
docker ps   # should return an empty table, no error
```

> If you see `Cannot connect to the Docker daemon`, Colima is not running. Run `colima start` again.

---

### 3. Set up API keys

Copy the example env file and fill in your keys:

```bash
cp .env.example .env
```

Open `.env` and add your keys:

```
GEMINI_API_KEY=your_key_here
GROQ_API_KEY=your_key_here
```

Both keys are optional. The evaluator skips a provider if its key is missing. If `GEMINI_API_KEY` is not set, the `llm_judge` scoring method falls back to embedding similarity automatically.

Get free keys at:
- Gemini: [aistudio.google.com](https://aistudio.google.com/app/apikey)
- Groq: [console.groq.com](https://console.groq.com/keys)

---

### 4. Pull Ollama models

Ollama runs local LLMs on your machine. Start the Ollama server and pull the three models the evaluator expects:

```bash
ollama serve &   # start server in background (or in a separate terminal)

ollama pull llama3.1:8b
ollama pull mistral:7b
ollama pull qwen2.5:7b
```

Each model is 4–5 GB. This only needs to happen once — they are cached on disk after the first pull.

> If you skip this step the evaluator simply logs a warning and skips the Ollama models. Cloud models (Gemini, Groq) still work.

---

### 5. First build (takes ~10–15 min)

The first build is slow because `sentence-transformers` pulls PyTorch (~800 MB) and the `all-MiniLM-L6-v2` embedding model (~90 MB) into the image.

```bash
docker compose up --build
```

You only need `--build` when `backend/requirements.txt` changes. For all subsequent starts, see step 6.

Once the build is done you should see:

```
backend  | INFO:     Uvicorn running on http://0.0.0.0:8000
frontend | ▲ Next.js ready on http://localhost:3000
```

Open **http://localhost:3000** in your browser.

---

### 6. Day-to-day: start without rebuilding

After the first build, start the stack without `--build`. Docker reuses the cached image and starts in a few seconds:

```bash
colima start          # if not already running
ollama serve          # if not already running
docker compose up
```

Stop the stack with `Ctrl+C`, or in the background:

```bash
docker compose down
```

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

### 8. Live-reload with Tilt (optional)

[Tilt](https://tilt.dev) watches for file changes and automatically syncs them into the running container — no rebuild needed for Python code changes.

```bash
brew install tilt
tilt up
```

The Tiltfile syncs `backend/` into the container and restarts uvicorn on every save. Use this instead of `docker compose up` when actively working on the backend.

---

### When to rebuild

| Situation | Command |
|-----------|---------|
| First time / after `requirements.txt` changes | `docker compose up --build` |
| Normal start (code only changed) | `docker compose up` |
| Restart only the backend | `docker compose restart backend` |
| Force rebuild without Docker cache | `docker compose build --no-cache backend` |

---

### Troubleshooting

**`Cannot connect to the Docker daemon`**
Colima is not running. Run `colima start`.

**Backend starts but Ollama models show no results**
Ollama is not running or models are not pulled. Run `ollama serve` and check `ollama list`.

**`GEMINI_API_KEY not set` in backend logs**
The `.env` file is missing or the key is empty. Check step 3.

**Port 8000 or 3000 already in use**
Another process is using the port. Find and stop it: `lsof -i :8000` or `lsof -i :3000`.
