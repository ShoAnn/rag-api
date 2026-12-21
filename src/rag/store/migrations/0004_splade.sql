-- Embedder: splade (sparse, vocab 30522).
CREATE TABLE emb_splade (
    chunk_id BIGINT PRIMARY KEY REFERENCES chunks (id) ON DELETE CASCADE,
    embedding SPARSEVEC(30522) NOT NULL
);

CREATE INDEX emb_splade_embedding_idx
    ON emb_splade USING hnsw (embedding sparsevec_cosine_ops);

INSERT INTO embedders (name, kind, model_id, dim, table_name)
VALUES ('splade', 'sparse', 'fake:hashing-sparse-30522', 30522, 'emb_splade');
