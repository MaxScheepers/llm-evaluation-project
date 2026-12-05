"""Pin the judge settings before config.py reads .env, so the tests do not depend on the developer's .env."""

import os

os.environ["JUDGE_PROVIDER"] = "ollama"
# Set, not popped: load_dotenv() does not override variables that already exist.
os.environ["JUDGE_MODEL"] = "qwen2.5:7b"
os.environ["OPENROUTER_API_KEY"] = ""  # empty counts as missing
