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
    # run() führt danach einen Befehl im Container aus.
    # Hier: uvicorn neu starten damit die Änderungen aktiv werden.
    #
    live_update=[
        sync("./backend", "/app"),
        run("pkill -HUP -f uvicorn || true"),
    ],

    # ignore: Diese Dateien/Ordner werden von Tilt komplett ignoriert.
    # Ändert sich nur eval.db, soll kein Rebuild ausgelöst werden.
    ignore=["**/__pycache__", "**/*.pyc", "../results/"],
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
