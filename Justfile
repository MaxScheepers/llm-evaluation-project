# LLM Evaluation Framework — command runner
# Install: brew install just
# Usage:   just <recipe>

# List available commands
default:
    @just --list

# Start the full stack with live-reload (Tilt)
start:
    @echo "Starting Ollama..."
    @ollama serve &>/dev/null & sleep 1 || true
    @echo "Starting stack with Tilt..."
    tilt up

# Start in background (detached)
up:
    @ollama serve &>/dev/null & sleep 1 || true
    docker compose up -d

# Stop the stack
stop:
    docker compose down

# First-time setup: build images (slow — only needed once or after requirements.txt changes)
build:
    docker compose up --build

# Force rebuild from scratch (no cache)
rebuild:
    docker compose build --no-cache

# Restart only the backend
restart:
    docker compose restart backend

# Follow backend logs directly in terminal (open in a second terminal alongside just start)
logs:
    docker logs -f llm-eval-backend

# Run frontend locally with hot-reload (backend must be running via `just up`)
frontend:
    cd frontend && npm install && npm run dev

# Show running containers
ps:
    docker compose ps
