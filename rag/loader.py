"""
Document loading and chunking using Docling.

Key choices:
- DoclingLoader (langchain-docling) handles conversion of PDFs, DOCX, PPTX,
  HTML, images, and more via Docling's DocumentConverter.
- HybridChunker splits documents into token-aligned chunks that respect
  document structure (headings, tables, etc.).
- Chunks are enriched with contextualized text (heading breadcrumb prepended)
  so that embeddings carry surrounding context.
- Optional VLM pipeline: feeds each PDF page as an image to a vision model
  (e.g. ibm/granite-docling via Ollama) so figures, charts, and diagrams are
  described in natural language and become retrievable.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional

from langchain_core.documents import Document
from langchain_docling import DoclingLoader
from langchain_docling.loader import ExportType
from langchain_text_splitters import MarkdownHeaderTextSplitter

from docling.chunking import HybridChunker

from rag.config import (
    DEFAULT_EXPORT_TYPE,
    DEFAULT_MAX_CHUNK_TOKENS,
    DEFAULT_VLM_CONCURRENCY,
    DEFAULT_VLM_MAX_TOKENS,
    DEFAULT_VLM_MODEL,
    DEFAULT_VLM_PRESET,
    DEFAULT_VLM_RUNTIME,
    EMBED_MODEL_ID,
    SUPPORTED_EXTENSIONS,
)


def build_chunker(
    *,
    embed_model_id: str = EMBED_MODEL_ID,
    max_tokens: int = DEFAULT_MAX_CHUNK_TOKENS,
    merge_peers: bool = True,
) -> HybridChunker:
    """
    Build a HybridChunker whose token budget matches the embedding model.

    Using the same tokenizer as the embedding model ensures chunks never
    exceed the model's context window and produces reproducible sizes.
    """
    from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
    from transformers import AutoTokenizer

    tokenizer = HuggingFaceTokenizer(
        tokenizer=AutoTokenizer.from_pretrained(embed_model_id),
        max_tokens=max_tokens,
    )
    return HybridChunker(tokenizer=tokenizer, merge_peers=merge_peers)


def load_documents(
    sources: Iterable[str],
    *,
    export_type: ExportType = DEFAULT_EXPORT_TYPE,
    max_tokens: int = DEFAULT_MAX_CHUNK_TOKENS,
    embed_model_id: Optional[str] = None,
    merge_peers: bool = True,
    use_vlm: bool = False,
    vlm_preset: str = DEFAULT_VLM_PRESET,
    vlm_runtime: str = DEFAULT_VLM_RUNTIME,
    vlm_model: str = DEFAULT_VLM_MODEL,
    vlm_max_tokens: int = DEFAULT_VLM_MAX_TOKENS,
    vlm_concurrency: int = DEFAULT_VLM_CONCURRENCY,
) -> List[Document]:
    """
    Convert and chunk documents from *sources* into LangChain Documents.

    Parameters
    ----------
    sources:
        Paths to files, directories, or URLs.  Directories are expanded
        recursively to all supported file types.
    export_type:
        DOC_CHUNKS (default) — preserves Docling structure metadata.
        MARKDOWN — header-based splitting, useful for plain-text retrieval.
    max_tokens:
        Maximum tokens per chunk (aligned to embedding model tokenizer).
    embed_model_id:
        Override the embedding model used to build the tokenizer.
    merge_peers:
        Merge small adjacent sibling chunks to reduce fragmentation.
    use_vlm:
        When True, PDF pages are passed as images to a vision model so that
        figures, charts, tables, and diagrams are described in natural language
        before chunking.  Requires a running Ollama (or compatible) server.
    vlm_preset:
        Docling VLM preset name (e.g. "granite_docling").
    vlm_runtime:
        VLM serving backend: "ollama" | "api" | "lmstudio".
    vlm_model:
        Model name as known to the serving backend (e.g. "ibm/granite-docling").
    vlm_max_tokens:
        Max tokens the VLM may generate per page.
    vlm_concurrency:
        Number of pages sent to the VLM concurrently.

    Returns
    -------
    List[Document]
        Chunked LangChain Documents with rich metadata.
    """
    sources_list = _expand_sources(sources)
    if not sources_list:
        raise ValueError(
            "No supported documents found. Provide file paths, directories, or URLs."
        )

    chunker = build_chunker(
        embed_model_id=embed_model_id or EMBED_MODEL_ID,
        max_tokens=max_tokens,
        merge_peers=merge_peers,
    )

    if use_vlm:
        pdf_sources = [s for s in sources_list if s.lower().endswith(".pdf")]
        other_sources = [s for s in sources_list if s not in pdf_sources]
        raw_docs: List[Document] = []
        if other_sources:
            raw_docs.extend(
                DoclingLoader(
                    file_path=other_sources,
                    export_type=export_type,
                    chunker=chunker,
                ).load()
            )
        for pdf in pdf_sources:
            raw_docs.extend(
                _load_pdf_with_vlm(
                    source=pdf,
                    export_type=export_type,
                    chunker=chunker,
                    vlm_preset=vlm_preset,
                    vlm_runtime=vlm_runtime,
                    vlm_model=vlm_model,
                    vlm_max_tokens=vlm_max_tokens,
                    vlm_concurrency=vlm_concurrency,
                )
            )
    else:
        raw_docs = DoclingLoader(
            file_path=sources_list,
            export_type=export_type,
            chunker=chunker,
        ).load()

    if export_type == ExportType.DOC_CHUNKS:
        docs = [_enrich_metadata(doc, idx) for idx, doc in enumerate(raw_docs)]
    else:
        # MARKDOWN: re-split by headers and carry over source metadata.
        splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[
                ("#", "Header_1"),
                ("##", "Header_2"),
                ("###", "Header_3"),
            ]
        )
        docs = []
        for raw in raw_docs:
            for chunk in splitter.split_text(raw.page_content):
                chunk.metadata = {**(raw.metadata or {}), **(chunk.metadata or {})}
                docs.append(chunk)
        docs = [_enrich_metadata(doc, idx) for idx, doc in enumerate(docs)]

    return docs


# ---------------------------------------------------------------------------
# VLM pipeline
# ---------------------------------------------------------------------------

def _load_pdf_with_vlm(
    *,
    source: str,
    export_type: ExportType,
    chunker: HybridChunker,
    vlm_preset: str,
    vlm_runtime: str,
    vlm_model: str,
    vlm_max_tokens: int,
    vlm_concurrency: int,
) -> List[Document]:
    """
    Convert a single PDF using Docling's VLM pipeline.

    Each page is rendered as an image and sent to a vision model.  The model
    produces a structured text description (DocTags format) that Docling then
    parses back into its DoclingDocument representation — preserving tables,
    figures, headings, etc., even in scanned or image-heavy PDFs.
    """
    from docling.datamodel.base_models import ConversionStatus, InputFormat
    from docling.datamodel.pipeline_options import VlmConvertOptions, VlmPipelineOptions
    from docling.datamodel.vlm_engine_options import ApiVlmEngineOptions, VlmEngineType
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.pipeline.vlm_pipeline import VlmPipeline

    _RUNTIME_MAP = {
        "ollama": VlmEngineType.API_OLLAMA,
        "api": VlmEngineType.API,
        "lmstudio": VlmEngineType.API_LMSTUDIO,
    }
    runtime_type = _RUNTIME_MAP.get(vlm_runtime.lower())
    if runtime_type is None:
        raise ValueError(
            f"Unknown vlm_runtime '{vlm_runtime}'. Choose from: ollama | api | lmstudio"
        )

    engine_kwargs: dict = {
        "runtime_type": runtime_type,
        "concurrency": vlm_concurrency,
        "params": {
            "model": vlm_model,
            "max_tokens": vlm_max_tokens,
            "max_completion_tokens": vlm_max_tokens,
            "skip_special_tokens": True,
        },
    }
    # Generic API runtime needs an explicit URL.
    if runtime_type == VlmEngineType.API:
        engine_kwargs["url"] = "http://localhost:8000/v1/chat/completions"

    vlm_options = VlmConvertOptions.from_preset(
        vlm_preset,
        engine_options=ApiVlmEngineOptions(**engine_kwargs),
    )
    pipeline_options = VlmPipelineOptions(
        vlm_options=vlm_options,
        enable_remote_services=True,
    )
    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_cls=VlmPipeline,
                pipeline_options=pipeline_options,
            )
        }
    )

    result = converter.convert(source=source)
    if result.status != ConversionStatus.SUCCESS:
        raise RuntimeError(
            f"VLM conversion failed for '{source}': status={result.status}"
        )
    dl_doc = result.document

    if export_type == ExportType.MARKDOWN:
        splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[
                ("#", "Header_1"),
                ("##", "Header_2"),
                ("###", "Header_3"),
            ]
        )
        chunks = splitter.split_text(dl_doc.export_to_markdown())
        for chunk in chunks:
            chunk.metadata = {**(chunk.metadata or {}), "source": source, "vlm_preset": vlm_preset}
        return chunks

    # DOC_CHUNKS: use HybridChunker directly on the DoclingDocument.
    docs: List[Document] = []
    for i, chunk in enumerate(chunker.chunk(dl_doc=dl_doc)):
        enriched = chunker.contextualize(chunk=chunk)
        raw_meta = chunk.meta.export_json_dict() if chunk.meta else {}
        page_start, page_end = _page_span(raw_meta)
        doc_id = str(Path(source).name)
        meta: dict = {
            **raw_meta,
            "source": source,
            "doc_id": doc_id,
            "chunk_id": _make_chunk_id(doc_id, i, page_start, page_end),
            "chunk_index": i,
            "vlm_preset": vlm_preset,
            "char_count": len(enriched),
            "token_count_est": len(enriched.split()),
            "modality": _infer_modality(raw_meta),
        }
        if page_start is not None:
            meta["page"] = page_start
            meta["page_start"] = page_start
        if page_end is not None:
            meta["page_end"] = page_end
        heading = _first_heading(raw_meta)
        if heading:
            meta["heading"] = heading
        docs.append(Document(page_content=enriched, metadata=meta))

    return docs


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _expand_sources(sources: Iterable[str]) -> List[str]:
    """Expand directory paths; leave files and URLs unchanged."""
    result: List[str] = []
    for src in sources:
        p = Path(src)
        if p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix.lower() in SUPPORTED_EXTENSIONS:
                    result.append(str(child))
        else:
            result.append(src)
    # Deduplicate while preserving insertion order.
    return list(dict.fromkeys(result))


def _enrich_metadata(doc: Document, chunk_index: int) -> Document:
    """Normalise and add computed metadata fields."""
    meta = dict(doc.metadata or {})

    source = str(meta.get("source", "")).strip() or "unknown"
    meta["source"] = source

    doc_id = str(meta.get("doc_id") or Path(source).name or "unknown")
    meta["doc_id"] = doc_id

    page_start, page_end = _page_span(meta)
    if page_start is not None:
        meta.setdefault("page", page_start)
        meta["page_start"] = page_start
    if page_end is not None:
        meta["page_end"] = page_end

    meta.setdefault(
        "chunk_id",
        _make_chunk_id(doc_id, chunk_index, page_start, page_end),
    )
    meta["chunk_index"] = chunk_index
    meta["char_count"] = len(doc.page_content or "")
    meta["token_count_est"] = len((doc.page_content or "").split())
    meta["modality"] = str(meta.get("modality") or _infer_modality(meta))

    heading = _first_heading(meta)
    if heading:
        meta["heading"] = heading

    doc.metadata = meta
    return doc


def _make_chunk_id(
    doc_id: str,
    chunk_index: int,
    page_start: Optional[int],
    page_end: Optional[int],
) -> str:
    if page_start is None:
        return f"{doc_id}:c{chunk_index:05d}"
    if page_end is None or page_end == page_start:
        return f"{doc_id}:p{page_start}:c{chunk_index:05d}"
    return f"{doc_id}:p{page_start}-{page_end}:c{chunk_index:05d}"


def _page_span(meta: dict) -> tuple[Optional[int], Optional[int]]:
    """Extract (page_start, page_end) from flat or nested metadata."""
    def _first(keys: list[str]) -> Optional[int]:
        for k in keys:
            v = meta.get(k)
            if isinstance(v, int):
                return v
        # Check one level of nesting.
        for v in meta.values():
            if isinstance(v, dict):
                for k in keys:
                    vv = v.get(k)
                    if isinstance(vv, int):
                        return vv
        return None

    start = _first(["page_start", "page"])
    end = _first(["page_end"])
    if start is not None:
        return start, end if end is not None else start

    # Collect all page numbers from nested structure.
    pages: List[int] = []

    def _collect(node: object) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if k in {"page_no", "page", "page_number"} and isinstance(v, int):
                    pages.append(v)
                _collect(v)
        elif isinstance(node, list):
            for item in node:
                _collect(item)

    _collect(meta)
    if not pages:
        return None, None
    return min(pages), max(pages)


def _infer_modality(meta: dict) -> str:
    flat = str(meta).lower()
    if any(t in flat for t in ("chart", "plot", "graph")):
        return "chart"
    if any(t in flat for t in ("figure", "image", "picture")):
        return "image"
    if "table" in flat:
        return "table"
    return "text"


def _first_heading(meta: dict) -> Optional[str]:
    headings = meta.get("headings")
    if isinstance(headings, list) and headings:
        h = str(headings[0]).strip()
        return h[:300] if h else None
    h = meta.get("heading")
    if isinstance(h, str) and h.strip():
        return h.strip()[:300]
    return None
