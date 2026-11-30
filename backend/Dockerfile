FROM python:3.11-slim-trixie

WORKDIR /app

# Disable Python output buffering so logs appear immediately in Docker/Tilt
ENV PYTHONUNBUFFERED=1

# Copy the dependency lists before the source code so that the pip layers stay cached
# until the dependencies change.
COPY requirements.txt constraints.txt ./

# torch for the CPU only: the default Linux build pulls several GB of NVIDIA libraries,
# which nothing here uses. --no-deps because that index does not carry the pinned versions
# of torch's own dependencies; the next step installs them.
RUN pip install --no-cache-dir --no-deps torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt -c constraints.txt

# Download the embedding model (about 90 MB) at build time so that the container
# does not have to fetch it on first use.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

COPY . .

EXPOSE 8000

# 0.0.0.0 makes uvicorn reachable from outside the container.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
