# Docling RAG System

A Retrieval-Augmented Generation (RAG) pipeline that ingests documents (PDF,
DOCX, PPTX, HTML, images, and more), stores them in a vector database, and
answers questions using a local LLM — all running entirely on your machine,
with no external API keys required.

**Stack:**
- [Docling](https://github.com/docling-project/docling) — document parsing and chunking
- [Qdrant](https://qdrant.tech/) — vector store with hybrid (dense + BM25) search
- [Ollama](https://ollama.com/) — local LLM and vision model serving
- [LangChain](https://python.langchain.com/) — RAG chain orchestration

---

## Table of Contents

1. [Architecture](#architecture)
2. [Prerequisites](#prerequisites)
3. [Installation](#installation)
4. [Quick Start](#quick-start)
5. [CLI Reference](#cli-reference)
6. [Image Understanding (VLM)](#image-understanding-vlm)
7. [Python API](#python-api)
8. [Retrieval Modes](#retrieval-modes)
9. [Qdrant Storage Modes](#qdrant-storage-modes)
10. [Troubleshooting](#troubleshooting)
11. [Project Structure](#project-structure)

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        INGESTION                            │
│                                                             │
│  Documents ──► Docling Converter ──► HybridChunker          │
│  (PDF/DOCX/      (text extraction,    (token-aligned         │
│   PPTX/HTML/      table parsing,       structure-aware       │
│   images…)        layout detection)    chunks)               │
│                        │                                     │
│                   [VLM option]                               │
│               Vision model describes                        │
│               figures/charts/diagrams                       │
└───────────────────────┬─────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────┐
│                       INDEXING                              │
│                                                             │
│  Chunks ──► FastEmbed (dense vectors)  ──► Qdrant           │
│             + BM25    (sparse vectors)     (3 collections)  │
│                                           rag_docs          │
│                                           rag_docs_text     │
│                                           rag_docs_visual   │
└───────────────────────┬─────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────┐
│                      RETRIEVAL & GENERATION                 │
│                                                             │
│  Question ──► Qdrant retriever ──► top-K chunks             │
│               (hybrid search)                               │
│                    │                                        │
│                    ▼                                        │
│             Ollama LLM ──► Grounded answer + sources        │
└─────────────────────────────────────────────────────────────┘
```

**Three Qdrant collections are maintained automatically:**

| Collection | Contents | Use |
|---|---|---|
| `rag_docs` | All chunks (text + visual) | Default mixed retrieval |
| `rag_docs_text` | Text and table chunks only | `--mode text` |
| `rag_docs_visual` | Image and chart chunks only | `--mode visual` |

---

## Prerequisites

### 1. Python 3.10 or higher

```bash
python3 --version
# Python 3.10.x or above
```

### 2. uv (Python package manager)

```bash
# Install uv if not already present
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 3. Ollama — local LLM server

```bash
# Install Ollama
curl -fsSL https://ollama.com/install.sh | sh

# Pull the text generation model
ollama pull llama3.2:3b

# (Optional) Pull vision models for image understanding
ollama pull ibm/granite-docling    # best for Docling VLM pipeline
ollama pull granite3.2-vision      # alternative
ollama pull llama3.2-vision        # alternative
```

Verify Ollama is running:
```bash
ollama list
```

---

## Installation

### Step 1 — Clone or navigate to the project

```bash
cd /home/user/development/lab-eclogic03
```

### Step 2 — Install all dependencies

```bash
uv sync
```

This creates a `.venv/` directory and installs all 169 packages (Docling,
LangChain, Qdrant, PyTorch, FastEmbed, Transformers, etc.).

> First run downloads model weights (~1-2 GB). Subsequent runs are instant.

### Step 3 — Verify installation

```bash
uv run python -c "import docling, qdrant_client, langchain_docling; print('OK')"
# OK
```

---

## Quick Start

### Ingest a PDF and ask a question

```bash
uv run rag_cli.py \
  -f report.pdf \
  -q "What is this document about?"
```

### Ingest multiple documents at once

```bash
uv run rag_cli.py \
  -f doc1.pdf doc2.docx notes.md \
  -q "Summarise the key findings."
```

### Ingest an entire folder

```bash
uv run rag_cli.py \
  -f /path/to/docs/ \
  -q "What are the main risks?"
```

**Supported file formats:**
`.pdf` `.docx` `.pptx` `.xlsx` `.html` `.xml` `.md` `.txt` `.csv`
`.png` `.jpg` `.jpeg` `.tif` `.tiff` `.webp`

---

## CLI Reference

```
uv run rag_cli.py [OPTIONS]
```

### Input

| Flag | Default | Description |
|---|---|---|
| `-f`, `--file-path PATH…` | *(required)* | Files, directories, or URLs to ingest |
| `-q`, `--question TEXT` | `"What is this document about?"` | Question to ask |

### Chunking

| Flag | Default | Description |
|---|---|---|
| `--export-type` | `doc_chunks` | `doc_chunks` — preserves document structure metadata; `markdown` — splits on headers |
| `--max-chunk-tokens INT` | `1024` | Token limit per chunk, aligned to embedding model |

### Retrieval

| Flag | Default | Description |
|---|---|---|
| `--top-k INT` | `3` | Number of chunks to retrieve per query |
| `--mode` | `mixed` | `mixed` (all), `text` (text+tables), `visual` (images+charts) |
| `--no-sparse` | off | Disable BM25 hybrid search (dense vectors only) |

### Qdrant Storage

| Flag | Default | Description |
|---|---|---|
| `--qdrant-mode` | `embedded` | `embedded` (on-disk), `memory` (ephemeral), `remote` (server) |
| `--qdrant-location PATH` | `./data/qdrant` | Folder path (embedded) or server URL (remote) |
| `--reuse` | off | Skip ingestion and reuse existing Qdrant collection |

### Generator

| Flag | Default | Description |
|---|---|---|
| `--gen-model TEXT` | `llama3.2:3b` | Ollama model name for answer generation |

### VLM — Image Understanding

| Flag | Default | Description |
|---|---|---|
| `--use-vlm` | off | Enable vision model to describe images/charts in PDFs |
| `--vlm-model TEXT` | `ibm/granite-docling` | Vision model name in Ollama |
| `--vlm-runtime` | `ollama` | Backend: `ollama`, `api`, `lmstudio` |
| `--vlm-preset TEXT` | `granite_docling` | Docling VLM preset name |
| `--vlm-max-tokens INT` | `1024` | Max tokens the vision model generates per page |
| `--vlm-concurrency INT` | `4` | Pages processed in parallel |

---

## Image Understanding (VLM)

By default, Docling extracts text and tables from PDFs but does not describe
images or charts. Enabling the VLM pipeline sends each PDF page as an image
to a vision model, which produces natural-language descriptions that get
chunked and embedded alongside text.

### How it works

```
Standard:   PDF ──► text extraction ──► chunks ──► embed
VLM:        PDF ──► render pages as images ──► vision model
                ──► structured text (DocTags) ──► chunks ──► embed
```

### Step-by-step

**Step 1 — Ensure the vision model is available in Ollama**

```bash
ollama pull ibm/granite-docling
ollama list  # confirm it appears
```

**Step 2 — Run with `--use-vlm`**

```bash
uv run rag_cli.py \
  -f report.pdf \
  --use-vlm \
  --vlm-model ibm/granite-docling \
  --qdrant-mode memory \
  -q "What does the chart on page 3 show?"
```

**Step 3 — Use `--mode visual` to retrieve image/chart chunks**

```bash
uv run rag_cli.py \
  -f report.pdf \
  --use-vlm \
  --vlm-model ibm/granite-docling \
  --mode visual \
  -q "Describe all figures in this document."
```

### Choosing a vision model

| Model | Ollama name | Notes |
|---|---|---|
| IBM Granite Docling | `ibm/granite-docling` | **Recommended.** Trained for Docling's DocTags format; produces structured output |
| Granite 3.2 Vision | `granite3.2-vision` | Good general vision, free-form descriptions |
| Llama 3.2 Vision | `llama3.2-vision` | General-purpose vision model |

> **Performance note:** VLM ingestion is significantly slower than standard
> ingestion — expect roughly 5-30 seconds per PDF page depending on your GPU.
> Use `--reuse` on follow-up queries to skip re-processing.

---

## Python API

Use the `rag` package directly in your own scripts or notebooks.

### Basic usage

```python
import rag

# Step 1 — Ingest documents (run once)
rag.initialize(["report.pdf", "notes.docx"])

# Step 2 — Ask questions (run as many times as you like)
result = rag.ask("What are the main conclusions?")

print(result["answer"])
print(result["sources"])   # list of {source, page, modality, chunk_id, heading}
print(result["pages"])     # sorted list of page numbers referenced
```

### With persistent storage

```python
rag.initialize(
    ["report.pdf"],
    qdrant_mode="embedded",
    qdrant_location="./data/qdrant",
)
```

Reuse on next run (skip re-embedding):
```python
rag.initialize(
    ["report.pdf"],
    qdrant_mode="embedded",
    qdrant_location="./data/qdrant",
    reuse=True,
)
```

### With VLM image understanding

```python
rag.initialize(
    ["report.pdf"],
    use_vlm=True,
    vlm_model="ibm/granite-docling",
    vlm_runtime="ollama",
    qdrant_mode="memory",
)

result = rag.ask("What does the bar chart show?", mode="visual")
print(result["answer"])
```

### With a different LLM

```python
rag.initialize(
    ["report.pdf"],
    gen_model_id="llama3.1:8b",   # any model from `ollama list`
)
```

### Custom prompt

```python
rag.initialize(
    ["report.pdf"],
    prompt_template=(
        "Answer only in bullet points using the context below.\n\n"
        "Context:\n{context}\n\nQuestion: {input}\nAnswer:"
    ),
)
```

### Full `initialize()` signature

```python
rag.initialize(
    sources,                          # Iterable[str] — paths, dirs, or URLs
    export_type=ExportType.DOC_CHUNKS,
    max_tokens=1024,                  # chunk size
    top_k=3,                          # retrieved chunks per query
    qdrant_mode="embedded",           # embedded | memory | remote
    qdrant_location="./data/qdrant",
    use_sparse=True,                  # BM25 hybrid search
    gen_model_id="llama3.2:3b",
    prompt_template=None,             # custom prompt string
    reuse=False,                      # reuse existing collection
    use_vlm=False,                    # enable vision model
    vlm_preset="granite_docling",
    vlm_runtime="ollama",
    vlm_model="ibm/granite-docling",
    vlm_max_tokens=1024,
    vlm_concurrency=4,
)
```

### Full `ask()` signature

```python
result = rag.ask(
    question,          # str
    mode="mixed",      # mixed | text | visual
)
# Returns dict:
# {
#   "answer":  str,
#   "sources": [{"source", "page", "modality", "chunk_id", "heading"}, …],
#   "pages":   [int, …],
#   "context": [LangChain Document, …],
# }
```

---

## Retrieval Modes

| Mode | Collection searched | Best for |
|---|---|---|
| `mixed` | `rag_docs` (all chunks) | General questions, default |
| `text` | `rag_docs_text` | Text-heavy questions, methodology, findings |
| `visual` | `rag_docs_visual` | Questions about charts, figures, diagrams |

```bash
# CLI
uv run rag_cli.py -f report.pdf --mode text    -q "What is the methodology?"
uv run rag_cli.py -f report.pdf --mode visual  -q "What does the graph show?"
uv run rag_cli.py -f report.pdf --mode mixed   -q "Summarise the document."
```

```python
# Python API
rag.ask("What is the methodology?",  mode="text")
rag.ask("What does the graph show?", mode="visual")
rag.ask("Summarise the document.",   mode="mixed")
```

---

## Qdrant Storage Modes

| Mode | Flag | Persists? | Concurrent access | Best for |
|---|---|---|---|---|
| `embedded` | `--qdrant-mode embedded` | Yes (on disk) | No (one process) | Default, single-user |
| `memory` | `--qdrant-mode memory` | No | No | Quick tests, no lock issues |
| `remote` | `--qdrant-mode remote` | Yes (server) | Yes | Multi-user, production |

### Embedded (default) — persistent, single process

```bash
# First run — ingest and save
uv run rag_cli.py -f docs/ --qdrant-mode embedded --qdrant-location ./data/qdrant -q "..."

# Re-runs — reuse saved collection, skip re-embedding
uv run rag_cli.py -f docs/ --qdrant-mode embedded --qdrant-location ./data/qdrant --reuse -q "..."
```

### Memory — ephemeral, no lock file

```bash
uv run rag_cli.py -f docs/ --qdrant-mode memory -q "..."
```

### Remote — Qdrant server (concurrent access)

```bash
# Start Qdrant server with Docker
docker run -p 6333:6333 qdrant/qdrant

# Point the CLI at it
uv run rag_cli.py -f docs/ --qdrant-mode remote --qdrant-location localhost:6333 -q "..."
```

---

## Troubleshooting

### `RuntimeError: Storage folder … is already accessed by another instance`

A previous run left a lock file behind (e.g. after a crash or Ctrl+C).

**Fix:**
```bash
rm -f ./data/qdrant/.lock
```

**Prevent it:** use `--qdrant-mode memory` for one-off queries:
```bash
uv run rag_cli.py -f report.pdf --qdrant-mode memory -q "..."
```

---

### `RuntimeError: Collection 'rag_docs' not found` (when using `--reuse`)

The collection does not exist yet — you have not ingested documents into this
location before, or the path is different.

**Fix:** run without `--reuse` first to create the collection:
```bash
uv run rag_cli.py -f docs/ --qdrant-mode embedded --qdrant-location ./data/qdrant -q "..."
```

---

### `ollama: command not found` or `Connection refused`

Ollama is not installed or its server is not running.

```bash
# Check if Ollama is running
ollama list

# Start it manually if needed
ollama serve
```

---

### VLM conversion is very slow

Each PDF page is sent to a vision model individually. On CPU this can take
minutes per page.

- Use a GPU machine for VLM ingestion.
- Increase `--vlm-concurrency` if you have GPU memory to spare.
- Run VLM ingestion once with embedded Qdrant, then use `--reuse` for
  all follow-up queries.

```bash
# Ingest once (slow — runs vision model on every page)
uv run rag_cli.py -f report.pdf \
  --use-vlm --vlm-model ibm/granite-docling \
  --qdrant-mode embedded --qdrant-location ./data/qdrant \
  -q "initial question"

# All follow-up queries (fast — skips VLM and re-embedding)
uv run rag_cli.py -f report.pdf \
  --qdrant-mode embedded --qdrant-location ./data/qdrant \
  --reuse \
  -q "another question"
```

---

### `Token indices sequence length is longer than the specified maximum`

This is a harmless warning from the HuggingFace tokenizer. The HybridChunker
still respects the `--max-chunk-tokens` budget. You can suppress it by
reducing `--max-chunk-tokens` to `512`.

---

### Answer quality is poor

- Increase `--top-k` to retrieve more context: `--top-k 5`
- Try a larger generator model: `--gen-model llama3.1:8b`
- For image-heavy documents, enable VLM: `--use-vlm`
- Use `--mode text` for factual questions, `--mode visual` for chart questions

---

## Project Structure

```
lab-eclogic03/
│
├── rag_cli.py          # CLI entry point — run with `uv run rag_cli.py`
├── pyproject.toml      # Dependencies and project metadata
├── uv.lock             # Pinned dependency versions
│
├── rag/                # Core RAG package
│   ├── __init__.py     # Public API: initialize(), ask(), get_chain()
│   ├── config.py       # All constants — override via env vars or kwargs
│   ├── loader.py       # Docling document loading + HybridChunker + VLM pipeline
│   ├── store.py        # Qdrant vector store, QdrantRetriever
│   └── chain.py        # LangChain RAG chain, module-level singletons
│
└── data/
    └── qdrant/         # Embedded Qdrant storage (created on first run)
```

### Environment variables

All defaults in `rag/config.py` can be overridden with environment variables:

| Variable | Default | Description |
|---|---|---|
| `RAG_EMBED_MODEL_ID` | `intfloat/multilingual-e5-large` | FastEmbed model |
| `RAG_GEN_MODEL_ID` | `llama3.2:3b` | Ollama generator model |
| `RAG_MAX_CHUNK_TOKENS` | `1024` | Token limit per chunk |
| `RAG_TOP_K` | `3` | Retrieved chunks per query |
| `RAG_QDRANT_MODE` | `embedded` | Qdrant backend |
| `RAG_QDRANT_LOCATION` | `./data/qdrant` | Qdrant path or URL |
| `RAG_VLM_PRESET` | `granite_docling` | Docling VLM preset |
| `RAG_VLM_RUNTIME` | `ollama` | VLM serving backend |
| `RAG_VLM_MODEL` | `ibm/granite-docling` | Vision model name |
| `RAG_VLM_MAX_TOKENS` | `1024` | VLM tokens per page |

Set them in a `.env` file at the project root:

```bash
# .env
RAG_GEN_MODEL_ID=llama3.1:8b
RAG_TOP_K=5
RAG_QDRANT_MODE=memory
```
