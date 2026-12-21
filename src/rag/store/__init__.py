from rag.store.db import connect, connection
from rag.store.migrations import apply_migrations, list_migrations
from rag.store.repository import (
    DocumentSummary,
    EmbedderRow,
    StoredChunk,
    delete_source,
    fit_embedder,
    get_chunks,
    get_embedder_row,
    insert_chunks,
    list_documents,
    list_embedder_rows,
    upsert_embeddings,
)
from rag.store.search import RrfHit, SearchHit, hybrid_search, rrf, search_text, search_vectors


def __getattr__(name: str):
    # Lazy so `python -m rag.store.backfill` does not execute the module twice.
    if name == "backfill_embedder":
        from rag.store.backfill import backfill_embedder

        return backfill_embedder
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DocumentSummary",
    "EmbedderRow",
    "RrfHit",
    "SearchHit",
    "StoredChunk",
    "apply_migrations",
    "backfill_embedder",
    "connect",
    "connection",
    "delete_source",
    "fit_embedder",
    "get_chunks",
    "get_embedder_row",
    "hybrid_search",
    "insert_chunks",
    "list_documents",
    "list_embedder_rows",
    "list_migrations",
    "rrf",
    "search_text",
    "search_vectors",
    "upsert_embeddings",
]
