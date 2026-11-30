FROM python:3.11-slim

WORKDIR /app

# Disable Python output buffering so logs appear immediately in Docker/Tilt
ENV PYTHONUNBUFFERED=1

# Copy requirements.txt before the source code so that the pip layer stays cached
# until the dependencies change.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download the embedding model (about 90 MB) at build time so that the container
# does not have to fetch it on first use.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

COPY . .

EXPOSE 8000

# 0.0.0.0 makes uvicorn reachable from outside the container.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
