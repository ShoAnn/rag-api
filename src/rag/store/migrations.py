from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector

MIGRATIONS_DIR = Path(__file__).parent / "migrations"


def list_migrations(migrations_dir: Path = MIGRATIONS_DIR) -> list[tuple[str, Path]]:
    """(version, path) for every .sql migration, in filename order."""
    return [(path.stem, path) for path in sorted(migrations_dir.glob("*.sql"))]


def apply_migrations(conn: psycopg.Connection, migrations_dir: Path = MIGRATIONS_DIR) -> list[str]:
    """Apply pending migrations in order, each in its own transaction.

    Returns the versions applied by this call (already-applied are skipped).
    """
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version TEXT PRIMARY KEY,
            applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """
    )
    conn.commit()
    applied = {row["version"] for row in conn.execute("SELECT version FROM schema_migrations")}
    newly_applied: list[str] = []
    for version, path in list_migrations(migrations_dir):
        if version in applied:
            continue
        sql = path.read_text()
        with conn.transaction():
            conn.execute(sql)
            conn.execute("INSERT INTO schema_migrations (version) VALUES (%s)", (version,))
        newly_applied.append(version)
    if newly_applied:
        # 0001 creates the vector extension; connections opened before that
        # have no sparsevec adapter registered yet.
        register_vector(conn)
    return newly_applied
