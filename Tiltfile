# Start with: tilt up
# Stop with:  Ctrl+C, then tilt down

# ── Backend ────────────────────────────────────────────────────────────────
# The image name must match the one in docker-compose.yml.
docker_build(
    "llm-eval-backend",
    "./backend",
    # Copy changed files into the running container instead of rebuilding, then
    # restart it so uvicorn loads them. The restart aborts a running evaluation.
    # (pkill is not available in the python:3.11-slim image.)
    live_update=[
        sync("./backend", "/app"),
        restart_container(),
    ],
    # Paths are relative to ./backend; what .dockerignore lists (tests, caches, .venv)
    # is ignored as well, so running the tests does not restart the backend. results/ is
    # the database of a backend that was run outside Docker.
    ignore=["**/__pycache__", "**/*.pyc", "results/"],
)

# ── Frontend (Next.js) ─────────────────────────────────────────────────────
# Source changes are synced and picked up by Next.js hot reload. A dependency
# change rebuilds the image; node_modules exists only inside the container.
docker_build(
    "llm-eval-frontend",
    "./frontend",
    live_update=[
        fall_back_on(["./frontend/package.json", "./frontend/package-lock.json"]),
        sync("./frontend", "/app"),
    ],
    ignore=["./frontend/node_modules", "./frontend/.next"],
)

# ── MCP server ─────────────────────────────────────────────────────────────
# Like the backend: sync changed files, then restart so the server loads them.
docker_build(
    "llm-eval-mcp-server",
    "./mcp_server",
    live_update=[
        fall_back_on(["./mcp_server/requirements.txt"]),
        sync("./mcp_server", "/app"),
        restart_container(),
    ],
    ignore=["**/__pycache__", "**/*.pyc", ".venv", "tests", ".pytest_cache", ".ruff_cache"],
)

# ── Services ───────────────────────────────────────────────────────────────
docker_compose("./docker-compose.yml")

# Clickable links in the Tilt dashboard.
dc_resource(
    "backend",
    links=[
        link("http://localhost:8000/health", "Health Check"),
        link("http://localhost:8000/docs",   "API Docs (Swagger)"),
    ],
)

dc_resource(
    "mcp-server",
    resource_deps=["backend"],
    links=[
        link("http://127.0.0.1:8001/mcp", "MCP endpoint (for Claude Code, not a web page)"),
    ],
)

dc_resource(
    "frontend",
    resource_deps=["backend"],
    links=[
        link("http://localhost:3000", "Frontend"),
    ],
)
