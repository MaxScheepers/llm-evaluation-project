# Tiltfile
# Gestartet mit: tilt up
# Gestoppt mit:  tilt down (Ctrl+C im Terminal)
#
# Starlark-Syntax — sieht aus wie Python, ist eine abgespeckte Version davon.

# ── 1. Docker-Image definieren ─────────────────────────────────────────────
#
# docker_build() sagt Tilt: "Dieses Image gehört zu diesem Ordner."
# Tilt übernimmt ab jetzt die Kontrolle über den Build-Prozess.
#
# Parameter:
#   "llm-eval-backend"  → Name des Images (muss mit docker-compose.yml übereinstimmen)
#   "./backend"         → Build-Kontext (wo liegt das Dockerfile)
#
docker_build(
    "llm-eval-backend",
    "./backend",

    # live_update: Das ist der Kern von Tilt.
    # Anstatt bei jeder Änderung das komplette Image neu zu bauen,
    # schaut Tilt zuerst: "Kann ich das schneller lösen?"
    #
    # sync() kopiert geänderte Dateien direkt in den laufenden Container:
    #   - Quelle: "./backend"  (dein lokaler Ordner)
    #   - Ziel:   "/app"       (WORKDIR im Container, aus dem Dockerfile)
    #
    # restart_container() startet den Container nach dem Sync neu, damit uvicorn
    # die Änderungen lädt. pkill ist im python:3.11-slim-Image nicht vorhanden.
    #
    live_update=[
        sync("./backend", "/app"),
        restart_container(),
    ],

    # ignore: Diese Dateien/Ordner werden von Tilt komplett ignoriert.
    # Ändert sich nur eval.db, soll kein Rebuild ausgelöst werden.
    ignore=["**/__pycache__", "**/*.pyc", "../results/"],
)

# ── Frontend (Next.js) ─────────────────────────────────────────────────────
#
# node_modules wird nicht gesynct — das läuft nur im Container.
# Änderungen an Quellcode werden direkt in den Container kopiert;
# Next.js Hot Reload übernimmt den Rest (kein Neustart nötig).
#
docker_build(
    "llm-eval-frontend",
    "./frontend",
    live_update=[
        fall_back_on(["./frontend/package.json", "./frontend/package-lock.json"]),
        sync("./frontend", "/app"),
    ],
    ignore=["./frontend/node_modules", "./frontend/.next"],
)

# ── 2. docker-compose einbinden ────────────────────────────────────────────
#
# Tilt liest die bestehende docker-compose.yml und startet alle Services daraus.
# Wir müssen das Rad nicht neu erfinden — Tilt und docker-compose arbeiten zusammen.
#
docker_compose("./docker-compose.yml")

# ── 3. Ressource konfigurieren ─────────────────────────────────────────────
#
# dc_resource() erlaubt es einzelne Services aus der docker-compose.yml
# mit zusätzlichen Tilt-Einstellungen zu versehen.
#
# resource_deps: Wenn es später einen frontend-Service gibt, kann man hier
# angeben dass er erst startet wenn das backend bereit ist.
#
# links: Fügt im Tilt-Dashboard klickbare Links hinzu.
#
dc_resource(
    "backend",
    links=[
        link("http://localhost:8000/health", "Health Check"),
        link("http://localhost:8000/docs",   "API Docs (Swagger)"),
    ],
)

dc_resource(
    "frontend",
    resource_deps=["backend"],
    links=[
        link("http://localhost:3000", "Frontend"),
    ],
)
