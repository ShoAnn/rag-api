-- Dense: Qwen/Qwen3-Embedding-0.6B (1024d). Sparse: BM25 (word tokenization).
-- Replaces the fake bge_small/splade embedders and their tables.
ALTER TABLE embedders
    ADD COLUMN distance TEXT NOT NULL DEFAULT 'cosine'
        CHECK (distance IN ('cosine', 'euclidean', 'inner_product'));

DROP TABLE IF EXISTS emb_bge_small;
DELETE FROM embedders WHERE name = 'bge_small';
DROP TABLE IF EXISTS emb_splade;
DELETE FROM embedders WHERE name = 'splade';

CREATE TABLE emb_qwen3_embedding_0_6b (
    chunk_id BIGINT PRIMARY KEY REFERENCES chunks (id) ON DELETE CASCADE,
    embedding VECTOR(1024) NOT NULL
);

CREATE INDEX emb_qwen3_embedding_0_6b_embedding_idx
    ON emb_qwen3_embedding_0_6b USING hnsw (embedding vector_cosine_ops);

INSERT INTO embedders (name, kind, model_id, dim, table_name, distance)
VALUES (
    'qwen3_embedding_0_6b', 'dense', 'Qwen/Qwen3-Embedding-0.6B',
    1024, 'emb_qwen3_embedding_0_6b', 'cosine'
);

CREATE TABLE emb_bm25 (
    chunk_id BIGINT PRIMARY KEY REFERENCES chunks (id) ON DELETE CASCADE,
    embedding SPARSEVEC(30522) NOT NULL
);

CREATE INDEX emb_bm25_embedding_idx
    ON emb_bm25 USING hnsw (embedding sparsevec_cosine_ops);

INSERT INTO embedders (name, kind, model_id, dim, table_name, distance)
VALUES (
    'bm25', 'sparse',
    'bm25(k1=1.2,b=0.75,language=en,stopwords_clean=True)',
    30522, 'emb_bm25', 'cosine'
);
