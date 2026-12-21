from dataclasses import dataclass, field, replace
from typing import Any

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_OVERLAP = 200


@dataclass(frozen=True)
class Chunk:
    index: int
    text: str
    source: str
    page: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def chunk_pages(
    pages: list[str] | tuple[str, ...],
    *,
    source: str = "",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    """Chunk each page separately (never across pages); index is global."""
    chunks: list[Chunk] = []
    for page_number, page_text in enumerate(pages, start=1):
        for chunk in chunk_text(
            page_text,
            source=source,
            page=page_number,
            chunk_size=chunk_size,
            overlap=overlap,
        ):
            chunks.append(replace(chunk, index=len(chunks)))
    return chunks


def chunk_text(
    text: str,
    *,
    source: str = "",
    page: int | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    words = text.split()
    chunks: list[Chunk] = []
    start = 0

    while start < len(words):
        end = start
        length = 0

        while end < len(words):
            addition = len(words[end]) if end == start else len(words[end]) + 1
            if length + addition > chunk_size and end > start:
                break
            length += addition
            end += 1

        chunks.append(
            Chunk(index=len(chunks), text=" ".join(words[start:end]), source=source, page=page)
        )

        if end == len(words):
            break

        start = _overlap_start(words, start, end, overlap)

    return chunks


def _overlap_start(words: list[str], start: int, end: int, overlap: int) -> int:
    next_start = end
    length = 0

    while next_start > start:
        addition = (
            len(words[next_start - 1]) if next_start == end else len(words[next_start - 1]) + 1
        )
        if length + addition > overlap:
            break
        length += addition
        next_start -= 1

    if next_start <= start:
        next_start = end

    return next_start
