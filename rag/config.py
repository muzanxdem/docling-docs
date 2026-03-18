"""
Configuration constants for the Docling RAG system.

All values can be overridden via environment variables or by passing keyword
arguments directly to the initializer functions.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_docling.loader import ExportType

load_dotenv()


# ---------------------------------------------------------------------------
# Embedding model
# ---------------------------------------------------------------------------
# intfloat/multilingual-e5-large is well-supported by Qdrant's FastEmbed and
# works across many languages. Change to any model available in the FastEmbed
# model list: https://qdrant.github.io/fastembed/examples/Supported_Models/
EMBED_MODEL_ID: str = os.getenv(
    "RAG_EMBED_MODEL_ID", "intfloat/multilingual-e5-large"
)

# ---------------------------------------------------------------------------
# Generator LLM (via Ollama)
# ---------------------------------------------------------------------------
# Run `ollama pull llama3.2:3b` to download the model.
# Swap for any model returned by `ollama list`.
GEN_MODEL_ID: str = os.getenv("RAG_GEN_MODEL_ID", "llama3.2:3b")

# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
# Token limit per chunk — aligns with the embedding model's context window.
DEFAULT_MAX_CHUNK_TOKENS: int = int(os.getenv("RAG_MAX_CHUNK_TOKENS", "1024"))

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
DEFAULT_TOP_K: int = int(os.getenv("RAG_TOP_K", "3"))

# Docling export type: DOC_CHUNKS preserves document structure metadata.
# Switch to MARKDOWN for header-based splitting.
DEFAULT_EXPORT_TYPE: ExportType = ExportType.DOC_CHUNKS

# ---------------------------------------------------------------------------
# Qdrant vector store
# ---------------------------------------------------------------------------
DEFAULT_QDRANT_MODE: str = os.getenv(
    "RAG_QDRANT_MODE", "embedded"
)  # embedded | remote | memory

DEFAULT_QDRANT_LOCATION: str = os.getenv(
    "RAG_QDRANT_LOCATION",
    str(Path(__file__).resolve().parents[1] / "data" / "qdrant"),
)

# Collection names
COLLECTION_NAME: str = "rag_docs"
TEXT_COLLECTION_NAME: str = "rag_docs_text"
VISUAL_COLLECTION_NAME: str = "rag_docs_visual"

# ---------------------------------------------------------------------------
# Supported input file extensions (mirrors Docling's format support)
# ---------------------------------------------------------------------------
SUPPORTED_EXTENSIONS: tuple[str, ...] = (
    ".pdf",
    ".docx",
    ".pptx",
    ".xlsx",
    ".csv",
    ".html",
    ".xml",
    ".txt",
    ".md",
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
    ".webp",
)

# ---------------------------------------------------------------------------
# VLM pipeline (image understanding in PDFs)
# ---------------------------------------------------------------------------
# When use_vlm=True, Docling feeds each PDF page as an image to a vision model
# which describes figures, charts, diagrams, and scanned text in natural language.
#
# Preset: matches the VLM model family.
#   "granite_docling" → ibm/granite-docling (Ollama) or granite3.2-vision
#   "smoldocling"     → SmolDocling (HuggingFace)
#
# Runtime: how the VLM is served.
#   "ollama"    → local Ollama server (recommended, uses API_OLLAMA engine)
#   "api"       → OpenAI-compatible /v1/chat/completions URL (e.g. vLLM)
#   "lmstudio"  → LM Studio local server
DEFAULT_VLM_PRESET: str = os.getenv("RAG_VLM_PRESET", "granite_docling")
DEFAULT_VLM_RUNTIME: str = os.getenv("RAG_VLM_RUNTIME", "ollama")
DEFAULT_VLM_URL: str = os.getenv("RAG_VLM_URL", "http://localhost:11434")
DEFAULT_VLM_MODEL: str = os.getenv("RAG_VLM_MODEL", "ibm/granite-docling")
DEFAULT_VLM_MAX_TOKENS: int = int(os.getenv("RAG_VLM_MAX_TOKENS", "1024"))
DEFAULT_VLM_CONCURRENCY: int = int(os.getenv("RAG_VLM_CONCURRENCY", "4"))

# ---------------------------------------------------------------------------
# RAG prompt
# ---------------------------------------------------------------------------
DEFAULT_PROMPT_TEMPLATE: str = (
    "You are a helpful RAG assistant. Answer questions using only the context below.\n"
    "If the context does not contain enough information, say so.\n"
    "Where possible, cite the source and page number.\n\n"
    "Context:\n"
    "---------------------\n"
    "{context}\n"
    "---------------------\n\n"
    "Question: {input}\n"
    "Answer:"
)
