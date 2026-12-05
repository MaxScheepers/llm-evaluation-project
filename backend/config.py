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

# The models under test. The OpenRouter models are only used when OPENROUTER_API_KEY is
# set. Take small, cheap models that accept temperature and seed (reasoning models do not,
# and their thinking tokens would eat the output limit). Verify the IDs against
# https://openrouter.ai/api/v1/models: providers retire models.
OLLAMA_MODELS = ("llama3.1:8b", "mistral:7b")
OPENROUTER_MODELS = (
    "google/gemini-2.5-flash-lite",
    "deepseek/deepseek-v4-flash",
    "deepseek/deepseek-v4-pro",
)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_TIMEOUT_S = 120.0

# Per-request timeout for Ollama, for tested models and the judge. Covers loading the
# model into memory plus generation.
OLLAMA_TIMEOUT_S = 300.0

# Where the judge runs: "ollama" (local) or "openrouter" (a stronger cloud model). The judge
# should not come from the same model family as a tested model, so that no model is graded
# by its own family. The app does not check this.
JUDGE_PROVIDER = os.environ.get("JUDGE_PROVIDER", "ollama")
if JUDGE_PROVIDER not in ("ollama", "openrouter"):
    raise ValueError(f"JUDGE_PROVIDER must be 'ollama' or 'openrouter', not {JUDGE_PROVIDER!r}")
# Judge model. Ollama: pull it first (ollama pull qwen2.5:7b). OpenRouter: a model ID.
_DEFAULT_JUDGE_MODELS = {"ollama": "qwen2.5:7b", "openrouter": "openai/gpt-4.1"}
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", _DEFAULT_JUDGE_MODELS[JUDGE_PROVIDER])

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

# Max simultaneous calls per provider. OpenRouter: tested models and judge share this
# limit. Ollama: one local model at a time, because test models and the judge share 16 GB
# of memory.
PROVIDER_LIMITS: dict[str, int] = {"openrouter": 4, "ollama": 1}

# Total attempts (first try plus retries) per provider. OpenRouter rate-limits (429) and
# providers behind it fail now and then, but usually recover, so it gets more attempts.
# Ollama has no rate limit: a timeout there means overload or low memory, and a long
# retry chain would block the single Ollama slot (each attempt can take up to the full
# timeout).
ATTEMPTS_BY_PROVIDER: dict[str, int] = {"openrouter": 4, "ollama": 2}
