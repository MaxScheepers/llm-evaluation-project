FROM python:3.11-slim-trixie

WORKDIR /app

# Disable Python output buffering so logs appear immediately in Docker/Tilt
ENV PYTHONUNBUFFERED=1

# Copy the dependency lists before the source code so that the pip layers stay cached
# until the dependencies change.
COPY requirements.txt constraints.txt ./

RUN pip install --no-cache-dir -r requirements.txt -c constraints.txt

COPY . .

EXPOSE 8000

# 0.0.0.0 makes uvicorn reachable from outside the container.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
