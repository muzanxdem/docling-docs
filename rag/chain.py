"""
RAG chain — ties together loader, vector store, and LLM.

Module-level singletons (_CLIENT, _CHAIN, _RETRIEVERS) mean you can call
``initialize()`` once at startup and then call ``ask()`` many times without
re-embedding documents.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_docling.loader import ExportType
from langchain_ollama import OllamaLLM
from qdrant_client import QdrantClient

from rag.config import (
    COLLECTION_NAME,
    DEFAULT_EXPORT_TYPE,
    DEFAULT_MAX_CHUNK_TOKENS,
    DEFAULT_PROMPT_TEMPLATE,
    DEFAULT_QDRANT_LOCATION,
    DEFAULT_QDRANT_MODE,
    DEFAULT_TOP_K,
    DEFAULT_VLM_CONCURRENCY,
    DEFAULT_VLM_MAX_TOKENS,
    DEFAULT_VLM_MODEL,
    DEFAULT_VLM_PRESET,
    DEFAULT_VLM_RUNTIME,
    GEN_MODEL_ID,
)
from rag.loader import load_documents
from rag.store import (
    QdrantRetriever,
    build_retriever,
    build_store,
    load_existing_store,
)


# ---------------------------------------------------------------------------
# Module-level singletons
# ---------------------------------------------------------------------------

_CLIENT: Optional[QdrantClient] = None
_CHAIN: Any = None
_RETRIEVERS: Dict[str, QdrantRetriever] = {}
_CHAINS: Dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def initialize(
    sources: Iterable[str],
    *,
    export_type: ExportType = DEFAULT_EXPORT_TYPE,
    max_tokens: int = DEFAULT_MAX_CHUNK_TOKENS,
    top_k: int = DEFAULT_TOP_K,
    qdrant_mode: str = DEFAULT_QDRANT_MODE,
    qdrant_location: str = DEFAULT_QDRANT_LOCATION,
    use_sparse: bool = True,
    gen_model_id: str = GEN_MODEL_ID,
    prompt_template: Optional[str] = None,
    reuse: bool = False,
    use_vlm: bool = False,
    vlm_preset: str = DEFAULT_VLM_PRESET,
    vlm_runtime: str = DEFAULT_VLM_RUNTIME,
    vlm_model: str = DEFAULT_VLM_MODEL,
    vlm_max_tokens: int = DEFAULT_VLM_MAX_TOKENS,
    vlm_concurrency: int = DEFAULT_VLM_CONCURRENCY,
) -> None:
    """
    Ingest *sources* and initialise the global RAG chain.

    Parameters
    ----------
    sources:
        Paths, directories, or URLs to ingest.
    export_type:
        Chunking strategy: DOC_CHUNKS (default) or MARKDOWN.
    max_tokens:
        Token limit per chunk (aligned to embedding model).
    top_k:
        Number of chunks to retrieve per query.
    qdrant_mode:
        ``embedded`` (on-disk), ``memory`` (ephemeral), or ``remote``.
    qdrant_location:
        Path (embedded) or server URL (remote).
    use_sparse:
        Enable BM25 hybrid search alongside dense vectors.
    gen_model_id:
        Ollama model name for answer generation.
    prompt_template:
        Custom prompt.  Must contain ``{context}`` and ``{input}`` placeholders.
    reuse:
        If True, skip ingestion and reuse an existing Qdrant collection.
        Raises if the collection does not exist or is empty.
    use_vlm:
        Pass PDF pages through a vision model before chunking so that images,
        charts, and figures are described in text and become retrievable.
    vlm_preset:
        Docling VLM preset (e.g. "granite_docling").
    vlm_runtime:
        VLM backend: "ollama" | "api" | "lmstudio".
    vlm_model:
        Model name on the serving backend (e.g. "ibm/granite-docling").
    vlm_max_tokens:
        Max tokens the VLM generates per page.
    vlm_concurrency:
        Pages processed in parallel by the VLM.
    """
    global _CLIENT, _CHAIN, _RETRIEVERS, _CHAINS

    if reuse and qdrant_mode != "memory":
        _CLIENT, base_retriever = load_existing_store(
            mode=qdrant_mode,
            location=qdrant_location,
            collection_name=COLLECTION_NAME,
            top_k=top_k,
            use_sparse=use_sparse,
        )
    else:
        docs = load_documents(
            sources,
            export_type=export_type,
            max_tokens=max_tokens,
            use_vlm=use_vlm,
            vlm_preset=vlm_preset,
            vlm_runtime=vlm_runtime,
            vlm_model=vlm_model,
            vlm_max_tokens=vlm_max_tokens,
            vlm_concurrency=vlm_concurrency,
        )
        _CLIENT, base_retriever = build_store(
            docs,
            mode=qdrant_mode,
            location=qdrant_location,
            collection_name=COLLECTION_NAME,
            top_k=top_k,
            use_sparse=use_sparse,
        )

    _RETRIEVERS = {
        "mixed": build_retriever(_CLIENT, mode="mixed", top_k=top_k),
        "text": build_retriever(_CLIENT, mode="text", top_k=top_k),
        "visual": build_retriever(_CLIENT, mode="visual", top_k=top_k),
    }

    prompt = PromptTemplate.from_template(prompt_template or DEFAULT_PROMPT_TEMPLATE)
    llm = OllamaLLM(model=gen_model_id)

    _CHAINS = {
        name: _make_chain(retriever, llm, prompt)
        for name, retriever in _RETRIEVERS.items()
    }
    _CHAIN = _CHAINS["mixed"]


def ask(
    question: str,
    *,
    mode: str = "mixed",
) -> Dict[str, Any]:
    """
    Ask a question and return a structured response dict.

    Parameters
    ----------
    question:
        Natural-language question.
    mode:
        ``mixed`` (default), ``text``, or ``visual``.

    Returns
    -------
    dict with keys:
        - ``answer``  — LLM answer string
        - ``sources`` — list of source dicts (source, page, modality, chunk_id)
        - ``pages``   — sorted list of referenced page numbers
        - ``context`` — raw LangChain Document list
    """
    chain = get_chain(mode=mode)
    raw = chain.invoke({"input": question})
    return _normalize(raw)


def get_chain(*, mode: str = "mixed") -> Any:
    """Return the RAG chain for the given modality mode."""
    if not _CHAINS:
        raise RuntimeError(
            "RAG not initialised. Call rag.initialize(...) first."
        )
    mode = mode.lower().strip()
    if mode not in _CHAINS:
        raise ValueError(f"Unknown mode '{mode}'. Choose from: {sorted(_CHAINS)}")
    return _CHAINS[mode]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _make_chain(retriever: Any, llm: Any, prompt: PromptTemplate) -> Any:
    qa_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, qa_chain)


def _normalize(raw: Dict[str, Any]) -> Dict[str, Any]:
    context_docs: List[Document] = raw.get("context", []) or []
    sources = []
    pages: List[int] = []
    for doc in context_docs:
        meta = getattr(doc, "metadata", {}) or {}
        page = meta.get("page")
        if isinstance(page, int):
            pages.append(page)
        sources.append(
            {
                "source": meta.get("source", "unknown"),
                "page": page,
                "modality": meta.get("modality", "text"),
                "chunk_id": meta.get("chunk_id"),
                "heading": meta.get("heading"),
            }
        )
    return {
        "answer": str(raw.get("answer", "")).strip(),
        "sources": sources,
        "pages": sorted(set(pages)),
        "context": context_docs,
    }
