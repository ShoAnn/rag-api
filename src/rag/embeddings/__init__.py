from rag.embeddings.api import ApiEmbedder, FakeApiEmbedder
from rag.embeddings.base import Distance, Embedder, SparseEmbedding
from rag.embeddings.dense import (
    DenseConfig,
    DenseEmbedder,
    HashingDenseEmbedder,
    Qwen3Embedder,
    QwenEmbedder,
)
from rag.embeddings.sparse import (
    BM25Embedder,
    HashingSparseEmbedder,
    SparseConfig,
    SparseEmbedder,
    tokenize_words,
)

# Registry of known embedders. Name is identity: swapping the model behind a
# name requires a new name/table/migration (see rag.store.backfill).
EMBEDDERS: dict[str, Embedder] = {
    embedder.name: embedder
    for embedder in [
        Qwen3Embedder(),
        FakeApiEmbedder(name="openai_small", model_id="fake:hashing-dense-1536", dim=1536),
        BM25Embedder(),
    ]
}

# Embedders applied on ingest when none are requested (dense + sparse hybrid).
DEFAULT_EMBEDDER_NAMES = ["qwen3_embedding_0_6b", "bm25"]


def get_embedder(name: str) -> Embedder:
    try:
        return EMBEDDERS[name]
    except KeyError:
        known = ", ".join(sorted(EMBEDDERS))
        raise KeyError(f"Unknown embedder {name!r}; known embedders: {known}") from None


__all__ = [
    "DEFAULT_EMBEDDER_NAMES",
    "EMBEDDERS",
    "ApiEmbedder",
    "BM25Embedder",
    "DenseConfig",
    "DenseEmbedder",
    "Distance",
    "Embedder",
    "FakeApiEmbedder",
    "HashingDenseEmbedder",
    "HashingSparseEmbedder",
    "Qwen3Embedder",
    "QwenEmbedder",
    "SparseConfig",
    "SparseEmbedder",
    "SparseEmbedding",
    "get_embedder",
    "tokenize_words",
]
