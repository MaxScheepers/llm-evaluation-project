FROM python:3.11-slim-trixie

WORKDIR /app

# Disable Python output buffering so logs appear immediately in Docker/Tilt
ENV PYTHONUNBUFFERED=1

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# No root inside the container. The user owns /app, so Tilt's live update can write into it.
RUN useradd --no-create-home --shell /usr/sbin/nologin mcp && chown mcp:mcp /app
COPY --chown=mcp:mcp . .
USER mcp

# Inside the container the server listens on all interfaces, so Docker can forward the port.
# docker-compose.yml publishes it on 127.0.0.1 only, and the Host/Origin check in app.py
# rejects requests that do not name localhost. MCP_IN_CONTAINER allows 0.0.0.0 and the
# compose host name "backend" (see config.py).
ENV MCP_IN_CONTAINER=1
ENV MCP_BIND_HOST=0.0.0.0
EXPOSE 8001

CMD ["python", "app.py"]
