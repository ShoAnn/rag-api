import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import psycopg
from pgvector import SparseVector, Vector
from psycopg.types.json import Jsonb

from rag.embeddings import Embedder, SparseEmbedding
from rag.ingestion.chunking import Chunk

_TABLE_NAME_RE = re.compile(r"^emb_[a-z0-9_]+$")


@dataclass(frozen=True)
class StoredChunk:
    id: int
    source: str
    page: int | None
    text: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class DocumentSummary:
    source: str
    chunk_count: int
    page_count: int
    min_page: int | None
    max_page: int | None


@dataclass(frozen=True)
class EmbedderRow:
    name: str
    kind: str
    model_id: str
    dim: int
    table_name: str
    distance: str = "cosine"


def get_embedder_row(conn: psycopg.Connection, name: str) -> EmbedderRow | None:
    row = conn.execute(
        "SELECT name, kind, model_id, dim, table_name, distance FROM embedders WHERE name = %s",
        (name,),
    ).fetchone()
    return EmbedderRow(**row) if row else None


def require_embedder_row(conn: psycopg.Connection, name: str) -> EmbedderRow:
    row = get_embedder_row(conn, name)
    if row is None:
        raise LookupError(f"no embedder registered as {name!r}")
    return row


def list_embedder_rows(conn: psycopg.Connection) -> list[EmbedderRow]:
    rows = conn.execute(
        "SELECT name, kind, model_id, dim, table_name, distance FROM embedders ORDER BY name"
    ).fetchall()
    return [EmbedderRow(**row) for row in rows]


def validated_table_name(row: EmbedderRow) -> str:
    """table_name gets interpolated into SQL; only ever trust this shape."""
    if not _TABLE_NAME_RE.match(row.table_name):
        raise ValueError(f"unsafe embedder table_name: {row.table_name!r}")
    return row.table_name


def validate_embedder_matches(conn: psycopg.Connection, embedder: Embedder) -> EmbedderRow:
    row = require_embedder_row(conn, embedder.name)
    expected = (
        embedder.kind,
        embedder.model_id,
        embedder.dim,
        embedder.table_name,
        embedder.distance,
    )
    actual = (row.kind, row.model_id, row.dim, row.table_name, row.distance)
    if actual != expected:
        raise ValueError(
            f"embedder {embedder.name!r} does not match registry row: "
            f"expected kind/model_id/dim/table_name/distance={expected}, registry={actual}"
        )
    validated_table_name(row)
    return row


def fit_embedder(conn: psycopg.Connection, embedder: Embedder, *, force: bool = False) -> None:
    """Fit corpus-dependent embedders (e.g. BM25) on all chunk texts."""
    if not getattr(embedder, "requires_corpus_fit", False):
        return
    if embedder.is_fitted and not force:
        return
    rows = conn.execute("SELECT text FROM chunks ORDER BY id").fetchall()
    embedder.fit([row["text"] for row in rows])


def to_pgvector(vector: list[float] | SparseEmbedding, dim: int) -> Any:
    if isinstance(vector, SparseEmbedding):
        return SparseVector(dict(zip(vector.indices, vector.values, strict=True)), dim)
    return Vector(vector)


def insert_chunks(
    conn: psycopg.Connection, chunks: Sequence[Chunk], *, replace_source: bool = True
) -> list[int]:
    """Insert chunks in one transaction; returns ids in input order.

    With replace_source, existing chunks (and their embeddings, via cascade)
    for the same sources are deleted first, so re-ingesting a document
    does not duplicate it.
    """
    if not chunks:
        return []
    ids: list[int] = []
    with conn.transaction():
        if replace_source:
            for source in {chunk.source for chunk in chunks}:
                conn.execute("DELETE FROM chunks WHERE source = %s", (source,))
        for chunk in chunks:
            row = conn.execute(
                """
                INSERT INTO chunks (source, page, text, metadata)
                VALUES (%s, %s, %s, %s)
                RETURNING id
                """,
                (chunk.source, chunk.page, chunk.text, Jsonb(chunk.metadata or {})),
            ).fetchone()
            ids.append(row["id"])
    conn.commit()
    return ids


def delete_source(conn: psycopg.Connection, source: str) -> int:
    with conn.transaction():
        cursor = conn.execute("DELETE FROM chunks WHERE source = %s", (source,))
    conn.commit()
    return cursor.rowcount


def list_documents(
    conn: psycopg.Connection,
    *,
    source: str | None = None,
    page: int | None = None,
    limit: int = 50,
    offset: int = 0,
) -> tuple[list[DocumentSummary], int]:
    """Per-source chunk/page counts; returns (page of summaries, total sources)."""
    where = "WHERE (%s::text IS NULL OR source = %s) AND (%s::int IS NULL OR page = %s)"
    params: tuple[Any, ...] = (source, source, page, page)
    total = conn.execute(
        f"SELECT count(DISTINCT source) AS n FROM chunks {where}", params
    ).fetchone()["n"]
    rows = conn.execute(
        f"""
        SELECT source, count(*) AS chunk_count, count(DISTINCT page) AS page_count,
               min(page) AS min_page, max(page) AS max_page
        FROM chunks {where}
        GROUP BY source
        ORDER BY source
        LIMIT %s OFFSET %s
        """,
        (*params, limit, offset),
    ).fetchall()
    return [DocumentSummary(**row) for row in rows], total


def get_chunks(conn: psycopg.Connection, ids: Sequence[int]) -> dict[int, StoredChunk]:
    if not ids:
        return {}
    rows = conn.execute(
        "SELECT id, source, page, text, metadata FROM chunks WHERE id = ANY(%s)",
        (list(ids),),
    ).fetchall()
    return {
        row["id"]: StoredChunk(
            id=row["id"],
            source=row["source"],
            page=row["page"],
            text=row["text"],
            metadata=row["metadata"] or {},
        )
        for row in rows
    }


def upsert_embeddings(
    conn: psycopg.Connection,
    embedder: Embedder,
    items: Sequence[tuple[int, list[float] | SparseEmbedding]],
) -> int:
    """Insert/replace vectors for chunks in one embedder's table."""
    if not items:
        return 0
    row = validate_embedder_matches(conn, embedder)
    table = validated_table_name(row)
    params = [(chunk_id, to_pgvector(vector, embedder.dim)) for chunk_id, vector in items]
    with conn.transaction(), conn.cursor() as cursor:
        cursor.executemany(
            f"INSERT INTO {table} (chunk_id, embedding) VALUES (%s, %s) "
            "ON CONFLICT (chunk_id) DO UPDATE SET embedding = EXCLUDED.embedding",
            params,
        )
    conn.commit()
    return len(params)
