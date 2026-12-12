"""Central settings. Every other module reads config from here."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434"

LOCAL_MODEL = os.getenv("LOCAL_MODEL") or "llama3.2:3b"
OPENAI_MODEL = os.getenv("OPENAI_MODEL") or "gpt-4o"
GEMINI_MODEL = os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite"

DATA_DIR = ROOT / "data" / "synthetic"
CHROMA_DIR = ROOT / "chroma_db"
COLLECTION = "maya_personal_data"
EMBED_MODEL = "all-MiniLM-L6-v2"  # runs locally, free

# The synthetic data spans Nov 2 to Dec 20, 2026. Questions like "next week"
# are answered relative to this date so results are the same every run.
DEMO_TODAY = "2026-12-07 (Monday)"

LONG_CONTEXT_TOKENS = 4000      # above this, route summarization to Gemini
TOP_K = 6                       # documents retrieved for a normal question
TOP_K_SUMMARY = 25              # documents retrieved for a summary question
MAX_RELEVANT_DISTANCE = 0.72    # cosine distance; worse than this = "not relevant"

# Timeouts in seconds
CLOUD_TIMEOUT = 60
LOCAL_TIMEOUT = 120

# USD per 1M tokens (input, output). Check provider pricing pages before the report.
PRICES = {
    "local": (0.0, 0.0),
    "gpt4o": (2.50, 10.00),
    "gemini": (0.10, 0.40),  # estimate: confirm on ai.google.dev/pricing
}

ROUTE_LABELS = {
    "local": f"Llama 3.2 3B (local, {LOCAL_MODEL})",
    "gpt4o": f"GPT-4o ({OPENAI_MODEL})",
    "gemini": f"Gemini ({GEMINI_MODEL})",
}
