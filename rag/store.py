"""
Qdrant vector store — indexing and retrieval.

Architecture:
- Dense vectors via FastEmbed (intfloat/multilingual-e5-large by default).
- Sparse vectors via BM25 (Qdrant/bm25) for hybrid search with RRF fusion.
- Three collections are maintained:
    * rag_docs        — all chunks (text + visual)
    * rag_docs_text   — text and table chunks only
    * rag_docs_visual — image and chart chunks only
  This lets callers retrieve from all content or filter by modality.
- Points are stored with minimal payload (no large nested objects) so
  Qdrant keeps RAM usage low.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import List, Optional, Sequence

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Document as QdrantDocument,
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    PointStruct,
)

from rag.config import (
    COLLECTION_NAME,
    DEFAULT_QDRANT_MODE,
    DEFAULT_TOP_K,
    EMBED_MODEL_ID,
    TEXT_COLLECTION_NAME,
    VISUAL_COLLECTION_NAME,
)


# ---------------------------------------------------------------------------
# Retriever
# ---------------------------------------------------------------------------

class QdrantRetriever(BaseRetriever):
    """LangChain retriever backed by a Qdrant collection."""

    client: QdrantClient
    collection_name: str
    top_k: int = DEFAULT_TOP_K
    vector_name: Optional[str] = None
    modality_filter: Optional[Sequence[str]] = None

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Optional[CallbackManagerForRetrieverRun] = None,
    ) -> List[Document]:
        vname = self.vector_name or _dense_vector_name(self.client, self.collection_name)
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=QdrantDocument(text=query, model=EMBED_MODEL_ID),
            using=vname,
            limit=self.top_k,
            query_filter=_modality_filter(self.modality_filter),
            with_payload=True,
            with_vectors=False,
        )
        docs = []
        for point in getattr(response, "points", []) or []:
            payload = getattr(point, "payload", {}) or {}
            content = payload.get("text") or ""
            docs.append(Document(page_content=content, metadata=payload))
        return docs


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_store(
    docs: List[Document],
    *,
    mode: str = DEFAULT_QDRANT_MODE,
    location: str = ":memory:",
    collection_name: str = COLLECTION_NAME,
    top_k: int = DEFAULT_TOP_K,
    use_sparse: bool = True,
    split_by_modality: bool = True,
) -> tuple[QdrantClient, QdrantRetriever]:
    """
    Embed *docs* and insert them into Qdrant, returning (client, retriever).

    Parameters
    ----------
    docs:
        Chunked LangChain Documents produced by :func:`rag.loader.load_documents`.
    mode:
        ``embedded``  — local on-disk Qdrant (persistent across runs).
        ``memory``    — in-process, discarded on exit.
        ``remote``    — connects to a running Qdrant server via HTTP.
    location:
        File-system path (embedded), or server URL (remote).
    collection_name:
        Base collection name.  Two additional modality-specific collections
        are created when *split_by_modality* is True.
    use_sparse:
        Enable BM25 sparse vectors for hybrid search.
    split_by_modality:
        Index text/table chunks and image/chart chunks into separate
        collections in addition to the combined collection.
    """
    if not docs:
        raise ValueError("docs must not be empty.")

    client = _build_client(mode=mode, location=location)
    _check_health(client, mode, location)
    client.set_model(EMBED_MODEL_ID)
    if use_sparse:
        client.set_sparse_model("Qdrant/bm25")

    text_docs = [d for d in docs if _modality(d) not in {"image", "chart"}]
    visual_docs = [d for d in docs if _modality(d) in {"image", "chart"}]

    if split_by_modality:
        _reset_collection(client, mode, TEXT_COLLECTION_NAME)
        _reset_collection(client, mode, VISUAL_COLLECTION_NAME)
        _upsert(client, TEXT_COLLECTION_NAME, text_docs, use_sparse=use_sparse)
        _upsert(client, VISUAL_COLLECTION_NAME, visual_docs, use_sparse=use_sparse)

    _reset_collection(client, mode, collection_name)
    _upsert(client, collection_name, docs, use_sparse=use_sparse)

    retriever = QdrantRetriever(
        client=client,
        collection_name=collection_name,
        top_k=top_k,
        vector_name=_dense_vector_name(client, collection_name),
    )
    return client, retriever


def build_retriever(
    client: QdrantClient,
    *,
    mode: str = "text",
    top_k: int = DEFAULT_TOP_K,
) -> QdrantRetriever:
    """
    Build a retriever for a specific modality mode.

    Parameters
    ----------
    mode:
        ``text``   — searches rag_docs_text (text + tables).
        ``visual`` — searches rag_docs_visual (images + charts).
        ``mixed``  — searches rag_docs (all chunks).
    """
    if mode == "text":
        col = _existing(client, TEXT_COLLECTION_NAME, COLLECTION_NAME)
        return QdrantRetriever(
            client=client,
            collection_name=col,
            top_k=top_k,
            modality_filter=("text", "table"),
            vector_name=_dense_vector_name(client, col),
        )
    if mode == "visual":
        col = _existing(client, VISUAL_COLLECTION_NAME, COLLECTION_NAME)
        return QdrantRetriever(
            client=client,
            collection_name=col,
            top_k=top_k,
            modality_filter=("image", "chart"),
            vector_name=_dense_vector_name(client, col),
        )
    # mixed
    col = _existing(client, COLLECTION_NAME, COLLECTION_NAME)
    return QdrantRetriever(
        client=client,
        collection_name=col,
        top_k=top_k,
        vector_name=_dense_vector_name(client, col),
    )


def load_existing_store(
    *,
    mode: str = DEFAULT_QDRANT_MODE,
    location: str,
    collection_name: str = COLLECTION_NAME,
    top_k: int = DEFAULT_TOP_K,
    use_sparse: bool = True,
) -> tuple[QdrantClient, QdrantRetriever]:
    """
    Attach to an existing Qdrant store without re-ingesting documents.

    Raises RuntimeError if the collection is missing or empty.
    """
    client = _build_client(mode=mode, location=location)
    _check_health(client, mode, location)

    if not client.collection_exists(collection_name):
        raise RuntimeError(
            f"Collection '{collection_name}' not found at {location}. "
            "Run initialize() first to ingest documents."
        )
    try:
        n = client.count(collection_name).count or 0
    except Exception:
        n = 0
    if n == 0:
        raise RuntimeError(
            f"Collection '{collection_name}' is empty. Re-run without --reuse."
        )

    client.set_model(EMBED_MODEL_ID)
    if use_sparse:
        client.set_sparse_model("Qdrant/bm25")

    retriever = QdrantRetriever(
        client=client,
        collection_name=collection_name,
        top_k=top_k,
        vector_name=_dense_vector_name(client, collection_name),
    )
    return client, retriever


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _build_client(*, mode: str, location: str) -> QdrantClient:
    mode = mode.strip().lower()
    if mode == "memory":
        return QdrantClient(location=":memory:")
    if mode == "embedded":
        path = Path(location).expanduser().resolve()
        path.mkdir(parents=True, exist_ok=True)
        return QdrantClient(path=str(path), check_compatibility=False)
    # remote
    url = location.strip()
    if not url.startswith(("http://", "https://")):
        url = f"http://{url}"
    return QdrantClient(url=url)


def _check_health(client: QdrantClient, mode: str, location: str) -> None:
    try:
        client.get_collections()
    except Exception as exc:
        raise RuntimeError(
            f"Qdrant health-check failed (mode={mode}, location={location})."
        ) from exc


def _reset_collection(client: QdrantClient, mode: str, name: str) -> None:
    """Delete the collection so it can be recreated fresh (embedded/memory only)."""
    if mode in {"embedded", "memory"} and client.collection_exists(name):
        client.delete_collection(name)


def _ensure_collection(
    client: QdrantClient, name: str, *, use_sparse: bool
) -> None:
    if client.collection_exists(name):
        return
    kwargs: dict = {
        "collection_name": name,
        "vectors_config": client.get_fastembed_vector_params(),
    }
    if use_sparse:
        sparse_cfg = client.get_fastembed_sparse_vector_params()
        if sparse_cfg:
            kwargs["sparse_vectors_config"] = sparse_cfg
    client.create_collection(**kwargs)


def _upsert(
    client: QdrantClient,
    collection_name: str,
    docs: List[Document],
    *,
    use_sparse: bool,
) -> None:
    if not docs:
        return
    _ensure_collection(client, collection_name, use_sparse=use_sparse)
    dense_name = _dense_vector_name(client, collection_name)
    points: List[PointStruct] = []
    for i, doc in enumerate(docs):
        meta = doc.metadata or {}
        payload = _compact_payload(meta)
        payload["text"] = doc.page_content
        point_key = str(payload.get("chunk_id") or f"{collection_name}:{i}")
        point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, point_key))
        points.append(
            PointStruct(
                id=point_id,
                vector={
                    dense_name: QdrantDocument(
                        text=doc.page_content,
                        model=EMBED_MODEL_ID,
                    )
                },
                payload=payload,
            )
        )
    client.upsert(collection_name=collection_name, points=points, wait=True)


def _compact_payload(meta: dict) -> dict:
    """Keep only scalar, query-friendly fields in the Qdrant payload."""
    keep = {
        "source", "doc_id", "chunk_id", "chunk_index",
        "page", "page_start", "page_end",
        "modality", "heading", "char_count", "token_count_est",
    }
    payload = {
        k: v
        for k, v in meta.items()
        if k in keep and isinstance(v, (str, int, float, bool, type(None)))
    }
    # Preserve origin filename from nested dl_meta if available.
    dl_meta = meta.get("dl_meta")
    if isinstance(dl_meta, dict):
        origin = dl_meta.get("origin")
        if isinstance(origin, dict) and "filename" in origin:
            payload["origin_filename"] = str(origin["filename"])
    return payload


def _dense_vector_name(client: QdrantClient, collection_name: str) -> str:
    try:
        info = client.get_collection(collection_name=collection_name)
        vectors = info.config.params.vectors
        if isinstance(vectors, dict) and vectors:
            return str(next(iter(vectors)))
    except Exception:
        pass
    return str(next(iter(client.get_fastembed_vector_params())))


def _modality(doc: Document) -> str:
    return str((doc.metadata or {}).get("modality", "text")).lower()


def _modality_filter(modalities: Optional[Sequence[str]]) -> Optional[Filter]:
    if not modalities:
        return None
    values = [str(v).lower() for v in modalities]
    if len(values) == 1:
        return Filter(
            must=[FieldCondition(key="modality", match=MatchValue(value=values[0]))]
        )
    return Filter(
        must=[FieldCondition(key="modality", match=MatchAny(any=values))]
    )


def _existing(client: QdrantClient, preferred: str, fallback: str) -> str:
    return preferred if client.collection_exists(preferred) else fallback
