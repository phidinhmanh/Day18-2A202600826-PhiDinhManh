"""Shared configuration for Lab 18."""

import os
from dotenv import load_dotenv

load_dotenv()

# --- API Keys ---
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# --- OpenAI client (LiteLLM/proxy-friendly) ---
# Override via .env to route to a local proxy or different model.
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "")  # "" = official OpenAI
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# --- Qdrant ---
QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
COLLECTION_NAME = "lab18_production"
NAIVE_COLLECTION = "lab18_naive"

# --- Embedding ---
EMBEDDING_MODEL = "BAAI/bge-m3"
EMBEDDING_DIM = 1024

# --- Chunking ---
HIERARCHICAL_PARENT_SIZE = 2048
HIERARCHICAL_CHILD_SIZE = 256
SEMANTIC_THRESHOLD = 0.85

# --- Search ---
BM25_TOP_K = 20
DENSE_TOP_K = 20
HYBRID_TOP_K = 20
RERANK_TOP_K = 3

# --- Paths ---
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
TEST_SET_PATH = os.path.join(os.path.dirname(__file__), "test_set.json")


def make_openai_client():
    """Single source of truth for OpenAI client construction.

    Honors OPENAI_BASE_URL (empty = default OpenAI endpoint) and OPENAI_MODEL.
    Auto-prepends http:// if the user forgot the scheme.
    Use this everywhere — never instantiate openai.OpenAI() directly.
    """
    from openai import OpenAI
    kwargs = {}
    if OPENAI_BASE_URL:
        url = OPENAI_BASE_URL
        if not url.startswith(("http://", "https://")):
            url = "http://" + url
        kwargs["base_url"] = url
    return OpenAI(**kwargs)


def chat_model() -> str:
    """Return the chat model name (from OPENAI_MODEL)."""
    return OPENAI_MODEL
