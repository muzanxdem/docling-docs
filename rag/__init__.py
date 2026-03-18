"""
Docling RAG system — public API.

Quickstart:
    from rag import initialize, ask

    initialize(["path/to/doc.pdf"])
    answer = ask("What is this document about?")
    print(answer["answer"])
"""

from rag.chain import initialize, ask, get_chain

__all__ = ["initialize", "ask", "get_chain"]
