-- Written once: shared content + embedder registry.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE chunks (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source TEXT NOT NULL,
    page INTEGER,
    text TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX chunks_source_idx ON chunks (source);

CREATE TABLE embedders (
    name TEXT PRIMARY KEY,
    kind TEXT NOT NULL CHECK (kind IN ('dense', 'sparse')),
    model_id TEXT NOT NULL,
    dim INTEGER NOT NULL CHECK (dim > 0),
    table_name TEXT NOT NULL UNIQUE
);
