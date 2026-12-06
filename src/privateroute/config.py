"""Central settings. Every other module reads config from here."""
import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

LOCAL_MODEL = os.getenv("LOCAL_MODEL", "llama3.2:3b")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")

DATA_DIR = "data/synthetic"
CHROMA_DIR = "chroma_db"
LONG_CONTEXT_TOKENS = 4000  # above this, route summarization to Claude
