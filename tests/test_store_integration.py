import os

import pytest

from rag.embeddings import EMBEDDERS, BM25Embedder, HashingDenseEmbedder
from rag.ingestion.chunking import Chunk
from rag.store import (
    apply_migrations,
    backfill_embedder,
    connect,
    delete_source,
    hybrid_search,
    insert_chunks,
    list_embedder_rows,
    search_text,
)

TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL")

pytestmark = pytest.mark.skipif(
    not TEST_DATABASE_URL, reason="TEST_DATABASE_URL not set (needs Postgres+pgvector)"
)


@pytest.fixture(scope="session")
def migrated_conn():
    conn = connect(TEST_DATABASE_URL)
    apply_migrations(conn)
    yield conn
    conn.close()


@pytest.fixture(autouse=True)
def clean_db(migrated_conn):
    migrated_conn.execute("TRUNCATE chunks RESTART IDENTITY CASCADE")
    migrated_conn.commit()
    yield


def _dense():
    # Hashing stand-in matching the Qwen registry row (avoids downloading the model).
    return HashingDenseEmbedder(
        name="qwen3_embedding_0_6b", model_id="Qwen/Qwen3-Embedding-0.6B", dim=1024
    )


def _sparse():
    return BM25Embedder()


def _chunks() -> list[Chunk]:
    return [
        Chunk(index=0, text="alpha beta gamma", source="a.pdf", page=1, metadata={"doc": "a"}),
        Chunk(index=1, text="tangki bahan bakar mesin", source="a.pdf", page=2),
        Chunk(index=2, text="omega sigma theta", source="b.pdf", page=1),
    ]


def test_migrations_idempotent_and_registry_matches(migrated_conn) -> None:
    assert apply_migrations(migrated_conn) == []
    rows = {row.name: row for row in list_embedder_rows(migrated_conn)}
    assert set(rows) == set(EMBEDDERS)
    for name, embedder in EMBEDDERS.items():
        row = rows[name]
        assert row.kind == embedder.kind
        assert row.model_id == embedder.model_id
        assert row.dim == embedder.dim
        assert row.table_name == embedder.table_name
        assert row.distance == embedder.distance


def test_insert_backfill_dense_and_sparse_search(migrated_conn) -> None:
    ids = insert_chunks(migrated_conn, _chunks())
    assert len(ids) == 3

    dense, sparse = _dense(), _sparse()
    for embedder in (dense, sparse):
        assert backfill_embedder(migrated_conn, embedder) == 3
        assert backfill_embedder(migrated_conn, embedder) == 0

    dense_hits = search_text(migrated_conn, dense, "tangki bahan bakar mesin", k=1)
    assert dense_hits[0].chunk.id == ids[1]
    assert dense_hits[0].chunk.page == 2
    assert dense_hits[0].score == pytest.approx(1.0, abs=0.02)

    sparse_hits = search_text(migrated_conn, sparse, "tangki bahan bakar mesin", k=1)
    assert sparse_hits[0].chunk.id == ids[1]


def test_hybrid_search_rrf(migrated_conn) -> None:
    ids = insert_chunks(migrated_conn, _chunks())
    dense, sparse = _dense(), _sparse()
    for embedder in (dense, sparse):
        backfill_embedder(migrated_conn, embedder)

    hits = hybrid_search(
        migrated_conn,
        [dense, sparse],
        "tangki bahan bakar mesin",
        k=2,
    )

    assert hits[0].chunk.id == ids[1]
    assert hits[0].score == pytest.approx(2 / 61)
    assert len({hit.chunk.id for hit in hits}) == len(hits)


def test_replace_source_and_cascade(migrated_conn) -> None:
    chunks = _chunks()
    first_ids = insert_chunks(migrated_conn, chunks)
    backfill_embedder(migrated_conn, _dense())

    second_ids = insert_chunks(migrated_conn, chunks)
    assert set(second_ids).isdisjoint(first_ids)
    count = migrated_conn.execute("SELECT count(*) AS n FROM chunks").fetchone()["n"]
    assert count == 3

    assert delete_source(migrated_conn, "a.pdf") == 2
    remaining = migrated_conn.execute(
        "SELECT count(*) AS n FROM emb_qwen3_embedding_0_6b"
    ).fetchone()["n"]
    assert remaining == 0
