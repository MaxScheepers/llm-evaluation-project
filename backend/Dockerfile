# ── Stage 1: base image ────────────────────────────────────────────────────
# python:3.11-slim ist das offizielle Python-Image in der minimalen Variante.
# "slim" bedeutet: nur das Nötigste, kein Compiler, keine Dev-Tools — kleineres Image.
FROM python:3.11-slim

# Alle folgenden Befehle laufen in /app innerhalb des Containers.
WORKDIR /app

# Disable Python output buffering so logs appear immediately in Docker/Tilt
ENV PYTHONUNBUFFERED=1

# ── Stage 2: Dependencies installieren ─────────────────────────────────────
# WICHTIG: requirements.txt wird SEPARAT und VOR dem Source-Code kopiert.
# Docker baut Images in Layers. Solange sich requirements.txt nicht ändert,
# wird dieser Layer gecacht — d.h. pip install läuft nur bei Änderungen neu.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Stage 3: sentence-transformers Modell vorabladen ───────────────────────
# Das Modell (all-MiniLM-L6-v2, ~90MB) wird beim ersten Aufruf von scoring.py
# heruntergeladen. Wir laden es hier während des Build-Schritts — damit ist es
# ins Image gebacken und der Container startet ohne Wartezeit.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# ── Stage 4: Source-Code kopieren ──────────────────────────────────────────
# Kommt nach pip install, damit Code-Änderungen den Dependency-Cache nicht invalidieren.
COPY . .

# Port dokumentieren (informativ — docker-compose mapped ihn nach außen).
EXPOSE 8000

# ── Startbefehl ────────────────────────────────────────────────────────────
# --host 0.0.0.0 ist entscheidend: ohne das hört uvicorn nur auf localhost
# *innerhalb* des Containers und ist von außen nicht erreichbar.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
