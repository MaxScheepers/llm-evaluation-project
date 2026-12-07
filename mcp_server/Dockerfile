FROM python:3.11-slim-trixie

WORKDIR /app

# Disable Python output buffering so logs appear immediately in Docker/Tilt
ENV PYTHONUNBUFFERED=1

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# No root inside the container.
RUN useradd --no-create-home --shell /usr/sbin/nologin mcp
USER mcp

# Inside the container the server listens on all interfaces, so Docker can forward the port.
# docker-compose.yml publishes it on 127.0.0.1 only, and the Host/Origin check in app.py
# rejects requests that do not name localhost.
ENV MCP_BIND_HOST=0.0.0.0
EXPOSE 8001

CMD ["python", "app.py"]
