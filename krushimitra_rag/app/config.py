"""Central configuration for KrushiMitra AI.

All tunable parameters live here so the rest of the codebase never
hardcodes paths, model names, or chunking parameters.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Load variables from a .env file (if present) into the process environment.
load_dotenv()

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
VECTORSTORE_DIR = BASE_DIR / "vectorstore"

KNOWLEDGE_BASE_PATH = DATA_DIR / "agriculture_knowledge.md"
TEST_QUESTIONS_PATH = DATA_DIR / "test_questions.json"

VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Gemini API
# --------------------------------------------------------------------------
GEMINI_API_KEY: str | None = os.environ.get("GEMINI_API_KEY")

# Chat / generation model.
# Change this constant to switch the generation model used across the app.
GEMINI_CHAT_MODEL: str = os.environ.get("GEMINI_CHAT_MODEL", "gemini-2.5-flash")

# Embedding model.
# Change this constant to switch the embedding model used across the app.
GEMINI_EMBEDDING_MODEL: str = os.environ.get(
    "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"
)

# Output dimensionality requested from the embedding model.
# gemini-embedding-001 supports Matryoshka Representation Learning (MRL),
# so we can request a smaller, cheaper-to-store vector while keeping
# good retrieval quality. 768 is a good balance of quality vs. storage size.
EMBEDDING_OUTPUT_DIMENSIONALITY: int = int(
    os.environ.get("EMBEDDING_OUTPUT_DIMENSIONALITY", "768")
)

# --------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------
# CHUNK_SIZE and CHUNK_OVERLAP are expressed in characters (not tokens),
# since we use a simple, dependency-free recursive character splitter.
#
# Why 800 / 150?
#   - The knowledge base is organized into fairly self-contained sections
#     (Soil Testing, NPK, Drip Irrigation, etc.), each roughly 150-400
#     words (~900-2400 characters) long.
#   - 800 characters is small enough that a chunk usually stays focused on
#     a single sub-topic (good for precise retrieval and for keeping the
#     Gemini context window small/cheap), while being large enough to
#     preserve enough surrounding context that a chunk is still
#     understandable on its own (avoids fragmenting a sentence/thought
#     across too many chunks).
#   - 150 characters of overlap (~19% of chunk size) ensures that content
#     near a chunk boundary (e.g., a table row or a sentence that
#     straddles two chunks) is not lost from *both* neighboring chunks,
#     without duplicating so much text that it bloats the index.
CHUNK_SIZE: int = int(os.environ.get("CHUNK_SIZE", "800"))
CHUNK_OVERLAP: int = int(os.environ.get("CHUNK_OVERLAP", "150"))

# --------------------------------------------------------------------------
# ChromaDB
# --------------------------------------------------------------------------
CHROMA_COLLECTION_NAME: str = "krushimitra_agriculture_kb"
CHROMA_PERSIST_DIR: str = str(VECTORSTORE_DIR)

# --------------------------------------------------------------------------
# Retrieval / Generation defaults
# --------------------------------------------------------------------------
DEFAULT_TOP_K: int = int(os.environ.get("DEFAULT_TOP_K", "5"))
DEFAULT_TEMPERATURE: float = float(os.environ.get("DEFAULT_TEMPERATURE", "0.2"))

# Minimum similarity (0-1, higher = more similar) below which a retrieved
# chunk is considered too weak to be trusted as supporting context.
MIN_RELEVANCE_SCORE: float = float(os.environ.get("MIN_RELEVANCE_SCORE", "0.35"))

# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------
LOG_LEVEL: str = os.environ.get("LOG_LEVEL", "INFO")

logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)


def get_logger(name: str) -> logging.Logger:
    """Return a module-level logger configured with the project's format."""
    return logging.getLogger(name)


@dataclass(frozen=True)
class ConfigError(Exception):
    """Raised when required configuration (e.g., API key) is missing."""

    message: str

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.message


def require_api_key() -> str:
    """Return the Gemini API key or raise a friendly ConfigError.

    Every entry point (Streamlit UI, FastAPI, scripts) should call this
    before attempting any Gemini API call, so the failure mode is a clear
    message instead of a cryptic SDK exception.
    """
    if not GEMINI_API_KEY:
        raise ConfigError(
            "GEMINI_API_KEY is not set. Create a .env file (copy .env.example "
            "to .env) and set GEMINI_API_KEY=<your key>, or export it as an "
            "environment variable before running this application."
        )
    return GEMINI_API_KEY
