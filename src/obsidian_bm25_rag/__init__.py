"""obsidian-bm25-rag: dependency-light BM25 + graph RAG over Markdown vaults."""

from .indexer import build_graph, query_context, main

__version__ = "0.1.0"
__all__ = ["build_graph", "query_context", "main"]
