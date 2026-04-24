"""
Application Configuration
"""

import os
from enum import Enum
from pathlib import Path
from dotenv import load_dotenv

load_dotenv() # Loads variables from .env into the system environment

# Project root = rag_api/  (two levels up from app/core/config.py)
_PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]


class RAGType(str, Enum):
    NAIVE = "naive"
    ADVANCED = "advanced"
    GRAPH = "graph"
    ALL_IN_ONE = "all_in_one"


# ── Data paths ───────────────────────────────────────────────────────────────
# Default: rag_api/data/  — override with DATA_BASE_PATH env variable.
BASE_PATH: Path = Path(os.getenv("DATA_BASE_PATH", str(_PROJECT_ROOT / "data")))
GRAPHS_DIR: Path = BASE_PATH / "graph"
VECTORS_DIR: Path = BASE_PATH
CHUNKS_NAIVE_DIR: Path = BASE_PATH / "chunks"

# ── Model settings ────────────────────────────────────────────────────────────
EMBED_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL_NAME: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# ── OpenAI ────────────────────────────────────────────────────────────────────
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")