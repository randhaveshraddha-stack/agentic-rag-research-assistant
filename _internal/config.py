"""Agentic RAG Research Assistant - Core Configuration"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
LOGS_DIR = PROJECT_ROOT / "logs"

# API Keys
OPENAAI_API_KEY = os.getenv("OPENAI_API_KEY")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

# Default configuration
DEFAULT_MAX_STEPS = int(os.getenv("MAX_STEPS", "5"))
DEFAULT_MAX_TOKENS = int(os.getenv("MAX_TOKENS", "4096")
DEFAULT_MAX_COST = float(os.getenv("MAX_COST", "0.10"))  # in USD
DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "claude-3-5-sonnet-20240620")

# Vector DB settings
VECTOR_DB_PATH = str(DATA_DIR / "vector_store")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

print("Configuration loaded successfully")