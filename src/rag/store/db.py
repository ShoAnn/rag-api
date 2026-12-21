from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from rag.config import Settings

DEFAULT_DATABASE_URL = "postgresql://rag:rag@localhost:5433/rag"


def connect(database_url: str | None = None) -> psycopg.Connection:
    url = database_url or Settings.from_env().database_url or DEFAULT_DATABASE_URL
    conn = psycopg.connect(url, row_factory=dict_row)
    # register_vector also registers sparsevec, but only when the extension
    # already exists; on a fresh DB it raises, and apply_migrations
    # re-registers after migration 0001 creates the extension.
    try:
        register_vector(conn)
    except psycopg.ProgrammingError:
        pass
    return conn


@contextmanager
def connection(database_url: str | None = None) -> Iterator[psycopg.Connection]:
    conn = connect(database_url)
    try:
        yield conn
    finally:
        conn.close()
