-- Embedder: bge_small (dense, 384). Template for every future embedder:
-- create its typed table + index, then insert its registry row.
CREATE TABLE emb_bge_small (
    chunk_id BIGINT PRIMARY KEY REFERENCES chunks (id) ON DELETE CASCADE,
    embedding VECTOR(384) NOT NULL
);

CREATE INDEX emb_bge_small_embedding_idx
    ON emb_bge_small USING hnsw (embedding vector_cosine_ops);

INSERT INTO embedders (name, kind, model_id, dim, table_name)
VALUES ('bge_small', 'dense', 'fake:hashing-dense-384', 384, 'emb_bge_small');
