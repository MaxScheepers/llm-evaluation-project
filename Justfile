# LLM Evaluation Framework — command runner
# Install: brew install just
# Usage:   just <recipe>

# List available commands
default:
    @just --list

# Start the full stack with live-reload (Tilt). Starts Docker Desktop and Ollama if needed.
start:
    @if ! docker info >/dev/null 2>&1; then echo "Starting Docker Desktop..."; open -a Docker; for i in $(seq 60); do docker info >/dev/null 2>&1 && break; sleep 2; done; fi
    @docker info >/dev/null 2>&1 || (echo "Docker not reachable after 120s. Check Docker Desktop." && exit 1)
    @just ollama
    @echo "Starting stack with Tilt..."
    tilt up

# Start Ollama in the background unless it already answers
[private]
ollama:
    @if ! curl -s -o /dev/null http://localhost:11434; then echo "Starting Ollama..."; ollama serve >/dev/null 2>&1 & for i in $(seq 15); do curl -s -o /dev/null http://localhost:11434 && break; sleep 1; done; fi

# Start in background (detached)
up: ollama
    docker compose up -d

# Stop the stack
stop:
    docker compose down

# Build the images and start the stack in the foreground (slow the first time)
build:
    docker compose up --build

# Force rebuild from scratch (no cache)
rebuild:
    docker compose build --no-cache

# Restart only the backend
restart:
    docker compose restart backend

# Score the judge errors of a run again from the stored answers (only the judge is called)
rescore run:
    docker compose exec backend python rescore.py {{run}}

# Follow backend logs directly in terminal (open in a second terminal alongside just start)
logs:
    docker compose logs -f backend

# Run the frontend on this machine with hot reload (backend: `just up`). Stops the frontend container, which uses the same port.
frontend:
    docker compose stop frontend
    cd frontend && npm ci && npm run dev -- --hostname localhost

# Run the MCP server tests on this machine (creates mcp_server/.venv on first use)
mcp-test:
    cd mcp_server && test -d .venv || python3 -m venv .venv
    cd mcp_server && .venv/bin/pip install -q -r requirements-dev.txt
    cd mcp_server && .venv/bin/ruff check . && .venv/bin/python -m pytest -q

# Show running containers
ps:
    docker compose ps
