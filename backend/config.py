"""
Settings of the backend in one place.

.env is loaded here, before any value is read. Every module that needs a setting imports
this one, so the order of the other imports does not matter.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

# One JSON file per dataset; the file name (without .json) is the dataset name.
# In the container this is /data/datasets (compose volume ./data:/data).
DATASETS_DIR = Path(__file__).parent.parent / "data" / "datasets"

# In the container this is /app/results/eval.db (compose volume ./results:/app/results).
DB_PATH = Path(__file__).parent / "results" / "eval.db"

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")

# The models under test. The Groq models are only used when GROQ_API_KEY is set.
# Verify Groq IDs against its /models endpoint: Groq retires models.
OLLAMA_MODELS = ("llama3.1:8b", "mistral:7b")
GROQ_MODELS = ("qwen/qwen3.8-27b", "allam-2-7b")

# Per-request timeout for Ollama, for tested models and the judge. Covers loading the
# model into memory plus generation.
OLLAMA_TIMEOUT_S = 300.0

# Local Ollama model used as judge. It should not be one of the models under test, so
# that no model grades itself. Pull with: ollama pull qwen2.5:7b
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "qwen2.5:7b")

# Generation settings for every model under test, local and cloud alike, so that the
# comparison is fair (Ollama would otherwise sample at its default temperature 0.8 and
# has no output limit by default). max_output_tokens is a safety limit well above the
# length these tasks need; it does not mean the same text length for every model, because
# their tokenizers differ. Each connector in models.py maps it to its API's name. All
# other sampling settings keep the provider's default. A run stores this dict. With
# temperature 0 the consistency metric checks how deterministic a model is rather than how
# much its answers vary.
GENERATION_CONFIG: dict[str, float | int] = {"temperature": 0.0, "seed": 42, "max_output_tokens": 1024}

# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------

# Times each task is run per model. 1: with temperature 0 and a fixed seed, more
# repetitions mostly repeat the same answer (consistency is a determinism check only).
DEFAULT_REPETITIONS = 1
MAX_REPETITIONS = 5
# Max tasks per category per run. A limited run takes the tasks used least so far, so
# consecutive small runs rotate through the whole dataset.
DEFAULT_TASKS_PER_CATEGORY = 3
MAX_TASKS_PER_CATEGORY = 10

# Max simultaneous calls per provider. Groq: 1000 OTPM rate limit. Ollama: one local
# model at a time, because test models and the judge share 16 GB of memory.
PROVIDER_LIMITS: dict[str, int] = {"groq": 1, "ollama": 1}

# Total attempts (first try plus retries) per provider. Groq rate-limits (429) and usually
# recovers, so it gets more attempts. Ollama has no rate limit: a timeout there means
# overload or low memory, and a long retry chain would block the single Ollama slot
# (each attempt can take up to the full timeout).
ATTEMPTS_BY_PROVIDER: dict[str, int] = {"groq": 4, "ollama": 2}
