-- Embedder: openai_small (dense, 1536).
CREATE TABLE emb_openai_small (
    chunk_id BIGINT PRIMARY KEY REFERENCES chunks (id) ON DELETE CASCADE,
    embedding VECTOR(1536) NOT NULL
);

CREATE INDEX emb_openai_small_embedding_idx
    ON emb_openai_small USING hnsw (embedding vector_cosine_ops);

INSERT INTO embedders (name, kind, model_id, dim, table_name)
VALUES ('openai_small', 'dense', 'fake:hashing-dense-1536', 1536, 'emb_openai_small');
