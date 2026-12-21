"""Fill one embedder's table from chunks; resumable and idempotent.

Add-a-model workflow:
  1. Implement the embedder (rag.embeddings) and register it in EMBEDDERS.
  2. Add a migration: create its emb_<name> table + index, insert registry row.
  3. Run apply_migrations.
  4. Run this backfill: python -m rag.store.backfill --embedder <name>

Never swap the model behind an existing embedder name: use a new name,
table, and migration, then backfill it.
"""

import argparse
import sys
from collections.abc import Sequence

import psycopg

from rag.embeddings import Embedder, get_embedder
from rag.store.db import connection
from rag.store.repository import (
    fit_embedder,
    upsert_embeddings,
    validate_embedder_matches,
    validated_table_name,
)


def backfill_embedder(
    conn: psycopg.Connection,
    embedder: Embedder,
    *,
    batch_size: int = 128,
    limit: int | None = None,
) -> int:
    """Embed every chunk missing from embedder's table. Returns vectors written."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    row = validate_embedder_matches(conn, embedder)
    # Corpus-fitted embedders (BM25) always refit on the full current corpus.
    fit_embedder(conn, embedder, force=True)
    table = validated_table_name(row)
    total = 0
    while limit is None or total < limit:
        this_batch = batch_size if limit is None else min(batch_size, limit - total)
        rows = conn.execute(
            f"""
            SELECT c.id, c.text FROM chunks AS c
            WHERE NOT EXISTS (SELECT 1 FROM {table} AS e WHERE e.chunk_id = c.id)
            ORDER BY c.id
            LIMIT %s
            """,
            (this_batch,),
        ).fetchall()
        if not rows:
            break
        vectors = embedder.embed_texts([r["text"] for r in rows])
        items = [(r["id"], vector) for r, vector in zip(rows, vectors, strict=True)]
        total += upsert_embeddings(conn, embedder, items)
    return total


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedder", required=True, help="registered embedder name")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--database-url", default=None)
    args = parser.parse_args(argv)

    embedder = get_embedder(args.embedder)
    with connection(args.database_url) as conn:
        count = backfill_embedder(conn, embedder, batch_size=args.batch_size, limit=args.limit)
    print(f"{embedder.name}: wrote {count} embeddings to {embedder.table_name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
