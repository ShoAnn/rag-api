from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import psycopg

from rag.embeddings import Embedder, SparseEmbedding
from rag.store.repository import (
    StoredChunk,
    fit_embedder,
    get_chunks,
    require_embedder_row,
    to_pgvector,
    validate_embedder_matches,
    validated_table_name,
)

_DISTANCE_OPERATORS = {"cosine": "<=>", "euclidean": "<->", "inner_product": "<#>"}


@dataclass(frozen=True)
class SearchHit:
    chunk: StoredChunk
    score: float


@dataclass(frozen=True)
class RrfHit:
    chunk_id: int
    score: float


def search_vectors(
    conn: psycopg.Connection,
    embedder_name: str,
    vector: list[float] | SparseEmbedding,
    *,
    k: int = 10,
    source: str | None = None,
) -> list[SearchHit]:
    """Cosine search in one embedder's table. Low level: caller embeds."""
    if k <= 0:
        raise ValueError("k must be positive")
    row = require_embedder_row(conn, embedder_name)
    table = validated_table_name(row)
    operator = _DISTANCE_OPERATORS.get(row.distance)
    if operator is None:
        raise ValueError(f"unsupported distance {row.distance!r} for embedder {embedder_name!r}")
    param = to_pgvector(vector, row.dim)
    score_expr = (
        f"1 - (e.embedding {operator} %s)"
        if row.distance == "cosine"
        else f"-(e.embedding {operator} %s)"
    )
    rows = conn.execute(
        f"""
        SELECT c.id, c.source, c.page, c.text, c.metadata,
               {score_expr} AS score
        FROM {table} AS e
        JOIN chunks AS c ON c.id = e.chunk_id
        WHERE (%s::text IS NULL OR c.source = %s)
        ORDER BY e.embedding {operator} %s
        LIMIT %s
        """,
        (param, source, source, param, k),
    ).fetchall()
    return [
        SearchHit(
            chunk=StoredChunk(
                id=r["id"],
                source=r["source"],
                page=r["page"],
                text=r["text"],
                metadata=r["metadata"] or {},
            ),
            score=float(r["score"]),
        )
        for r in rows
    ]


def search_text(
    conn: psycopg.Connection,
    embedder: Embedder,
    query: str,
    *,
    k: int = 10,
    source: str | None = None,
) -> list[SearchHit]:
    """Embed the query with `embedder`, then search its table."""
    validate_embedder_matches(conn, embedder)
    fit_embedder(conn, embedder)
    return search_vectors(conn, embedder.name, embedder.embed_query(query), k=k, source=source)


def rrf(
    rankings: Sequence[Iterable[int]],
    *,
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[RrfHit]:
    """Reciprocal Rank Fusion over ranked chunk-id lists. Pure function."""
    if k < 0:
        raise ValueError("k must be non-negative")
    if weights is not None and len(weights) != len(rankings):
        raise ValueError("weights must match the number of rankings")
    scores: dict[int, float] = {}
    best_rank: dict[int, int] = {}
    for ranking_index, ranking in enumerate(rankings):
        weight = 1.0 if weights is None else weights[ranking_index]
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + weight / (k + rank)
            if chunk_id not in best_rank or rank < best_rank[chunk_id]:
                best_rank[chunk_id] = rank
    return [
        RrfHit(chunk_id=chunk_id, score=score)
        for chunk_id, score in sorted(
            scores.items(), key=lambda item: (-item[1], best_rank[item[0]], item[0])
        )
    ]


def hybrid_search(
    conn: psycopg.Connection,
    embedders: Sequence[Embedder],
    query: str,
    *,
    k: int = 10,
    candidate_k: int | None = None,
    weights: Sequence[float] | None = None,
    source: str | None = None,
) -> list[SearchHit]:
    """Search several embedders and merge with RRF. Scores are RRF scores."""
    if not embedders:
        raise ValueError("hybrid_search requires at least one embedder")
    if k <= 0:
        raise ValueError("k must be positive")
    fetch_k = candidate_k or k * 5
    rankings: list[list[int]] = []
    for embedder in embedders:
        validate_embedder_matches(conn, embedder)
        fit_embedder(conn, embedder)
        hits = search_vectors(
            conn, embedder.name, embedder.embed_query(query), k=fetch_k, source=source
        )
        rankings.append([hit.chunk.id for hit in hits])
    merged = rrf(rankings, weights=weights)[:k]
    chunks = get_chunks(conn, [hit.chunk_id for hit in merged])
    return [
        SearchHit(chunk=chunks[hit.chunk_id], score=hit.score)
        for hit in merged
        if hit.chunk_id in chunks
    ]
