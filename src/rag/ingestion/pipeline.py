from pathlib import Path

from rag.ingestion.chunking import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP, Chunk, chunk_pages
from rag.ingestion.parser import parse_document


def ingest(
    path: str | Path,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    document = parse_document(path)
    pages = document.pages or (document.text,)
    return chunk_pages(
        pages,
        source=str(document.source),
        chunk_size=chunk_size,
        overlap=overlap,
    )
