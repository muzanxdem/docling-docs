#!/usr/bin/env python3
"""
Docling RAG — command-line interface.

Usage examples
--------------
# Ingest a PDF and ask a question
python rag_cli.py -f report.pdf -q "What is the main finding?"

# Ingest a directory of documents (persistent Qdrant on disk)
python rag_cli.py -f docs/ --qdrant-mode embedded --qdrant-location ./data/qdrant

# Reuse an existing Qdrant collection (skip re-embedding)
python rag_cli.py -f docs/ --reuse -q "Summarise the key risks."

# Use the visual retriever for chart/figure questions
python rag_cli.py -f report.pdf --mode visual -q "Describe the bar chart on page 4."

# Use a different Ollama model
python rag_cli.py -f notes.md --gen-model mistral:7b -q "What are the action items?"
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List

from langchain_docling.loader import ExportType

import rag


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _export_type(name: str) -> ExportType:
    return ExportType.DOC_CHUNKS if name == "doc_chunks" else ExportType.MARKDOWN


def _print_result(result: dict) -> None:
    print("\n" + "=" * 60)
    print("ANSWER")
    print("=" * 60)
    print(result["answer"] or "(no answer)")

    sources = result.get("sources") or []
    if sources:
        print("\nSOURCES")
        print("-" * 40)
        for s in sources[:10]:
            parts = [f"source={s.get('source', '?')}"]
            if s.get("page") is not None:
                parts.append(f"page={s['page']}")
            parts.append(f"modality={s.get('modality', '?')}")
            if s.get("heading"):
                parts.append(f"heading={s['heading']!r}")
            print("  " + "  ".join(parts))

    pages = result.get("pages") or []
    if pages:
        print(f"\nPages referenced: {', '.join(str(p) for p in pages)}")

    print("\nJSON output:")
    safe = {k: v for k, v in result.items() if k != "context"}
    print(json.dumps(safe, ensure_ascii=False, indent=2))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Docling RAG — ingest documents and answer questions.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Input
    parser.add_argument(
        "-f", "--file-path",
        nargs="+",
        required=True,
        metavar="PATH",
        help="Document paths, directories, or URLs to ingest.",
    )
    parser.add_argument(
        "-q", "--question",
        default="What is this document about?",
        help="Question to ask the RAG pipeline. (default: %(default)s)",
    )

    # Chunking
    parser.add_argument(
        "--export-type",
        choices=["doc_chunks", "markdown"],
        default="doc_chunks",
        help="Chunking strategy: doc_chunks (default) preserves structure; "
             "markdown splits on headers.",
    )
    parser.add_argument(
        "--max-chunk-tokens",
        type=int,
        default=1024,
        help="Max tokens per chunk. (default: %(default)s)",
    )

    # Retrieval
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of chunks to retrieve. (default: %(default)s)",
    )
    parser.add_argument(
        "--mode",
        choices=["mixed", "text", "visual"],
        default="mixed",
        help="Retrieval modality: mixed (default), text-only, or visual-only.",
    )
    parser.add_argument(
        "--no-sparse",
        action="store_true",
        help="Disable BM25 hybrid search (dense-only retrieval).",
    )

    # Qdrant
    parser.add_argument(
        "--qdrant-mode",
        choices=["embedded", "memory", "remote"],
        default="embedded",
        help="Qdrant backend: embedded (on-disk), memory (ephemeral), remote (server).",
    )
    parser.add_argument(
        "--qdrant-location",
        default=str(Path(__file__).resolve().parent / "data" / "qdrant"),
        help="Qdrant path (embedded) or server URL (remote). (default: %(default)s)",
    )
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="Skip ingestion and reuse an existing Qdrant collection.",
    )

    # Generator
    parser.add_argument(
        "--gen-model",
        default="llama3.2:3b",
        help="Ollama model for answer generation. (default: %(default)s)",
    )

    # VLM — image understanding
    vlm = parser.add_argument_group(
        "VLM (image understanding)",
        "Enable to let a vision model describe figures, charts, and diagrams in PDFs.",
    )
    vlm.add_argument(
        "--use-vlm",
        action="store_true",
        help="Pass PDF pages through a vision model before chunking.",
    )
    vlm.add_argument(
        "--vlm-model",
        default="ibm/granite-docling",
        help="Vision model name on the Ollama/API server. (default: %(default)s)\n"
             "Alternatives: granite3.2-vision, llama3.2-vision",
    )
    vlm.add_argument(
        "--vlm-runtime",
        choices=["ollama", "api", "lmstudio"],
        default="ollama",
        help="VLM serving backend. (default: %(default)s)",
    )
    vlm.add_argument(
        "--vlm-preset",
        default="granite_docling",
        help="Docling VLM preset name. (default: %(default)s)",
    )
    vlm.add_argument(
        "--vlm-max-tokens",
        type=int,
        default=1024,
        help="Max tokens the VLM generates per page. (default: %(default)s)",
    )
    vlm.add_argument(
        "--vlm-concurrency",
        type=int,
        default=4,
        help="Pages processed in parallel by the VLM. (default: %(default)s)",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print(f"Initialising RAG for {len(args.file_path)} source(s)…")
    if args.reuse:
        print("  (reusing existing Qdrant collection)")

    if args.use_vlm:
        print(f"  VLM enabled — model={args.vlm_model!r}, runtime={args.vlm_runtime!r}")
        print("  (PDF pages will be described by a vision model — this takes longer)")

    rag.initialize(
        sources=args.file_path,
        export_type=_export_type(args.export_type),
        max_tokens=args.max_chunk_tokens,
        top_k=args.top_k,
        qdrant_mode=args.qdrant_mode,
        qdrant_location=args.qdrant_location,
        use_sparse=not args.no_sparse,
        gen_model_id=args.gen_model,
        reuse=args.reuse,
        use_vlm=args.use_vlm,
        vlm_preset=args.vlm_preset,
        vlm_runtime=args.vlm_runtime,
        vlm_model=args.vlm_model,
        vlm_max_tokens=args.vlm_max_tokens,
        vlm_concurrency=args.vlm_concurrency,
    )

    print(f"\nAsking ({args.mode} mode): {args.question!r}")
    result = rag.ask(args.question, mode=args.mode)
    _print_result(result)


if __name__ == "__main__":
    main()
