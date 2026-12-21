import math
from types import SimpleNamespace

import pytest

from rag.embeddings import (
    EMBEDDERS,
    ApiEmbedder,
    BM25Embedder,
    DenseConfig,
    HashingDenseEmbedder,
    HashingSparseEmbedder,
    Qwen3Embedder,
    SparseConfig,
    SparseEmbedding,
    get_embedder,
    tokenize_words,
)


def test_registry_specs() -> None:
    qwen = EMBEDDERS["qwen3_embedding_0_6b"]
    assert qwen.kind == "dense"
    assert qwen.model_id == "Qwen/Qwen3-Embedding-0.6B"
    assert qwen.dim == 1024
    assert qwen.distance == "cosine"
    assert qwen.table_name == "emb_qwen3_embedding_0_6b"
    assert EMBEDDERS["openai_small"].kind == "dense"
    assert EMBEDDERS["openai_small"].dim == 1536
    bm25 = EMBEDDERS["bm25"]
    assert bm25.kind == "sparse"
    assert bm25.dim == 30522
    assert bm25.table_name == "emb_bm25"


def test_get_embedder_unknown() -> None:
    with pytest.raises(KeyError, match="Unknown embedder"):
        get_embedder("nope")


def test_dense_config_defaults() -> None:
    config = DenseConfig()
    assert config.model_id == "Qwen/Qwen3-Embedding-0.6B"
    assert config.dim == 1024
    assert config.distance == "cosine"
    assert config.normalize is True
    assert config.prefix == ""
    assert config.max_length == 512
    assert config.batch_size == 32

    embedder = Qwen3Embedder()
    assert embedder.config == config
    assert Qwen3Embedder(batch_size=4).config.batch_size == 4
    with pytest.raises(ValueError, match="distance must be one of"):
        DenseConfig(distance="manhattan")


def test_qwen3_embedder_with_fake_model() -> None:
    seen: list[list[str]] = []

    def tokenizer(texts, **kwargs):
        seen.append(list(texts))
        return {
            "input_ids": [[0] * len(text) for text in texts],
            "attention_mask": [[1, 1, 0] for _ in texts],
        }

    def model(**inputs):
        batch = len(inputs["input_ids"])
        hidden = [[[float(j), 1.0, 0.0, 0.0] for j in range(3)] for _ in range(batch)]
        return SimpleNamespace(last_hidden_state=hidden)

    embedder = Qwen3Embedder(dim=4, batch_size=2, prefix="P: ")
    embedder._tokenizer = tokenizer
    embedder._model = model

    vectors = embedder.embed_texts(["alpha", "beta gamma", "delta"])

    assert seen == [["P: alpha", "P: beta gamma"], ["P: delta"]]
    assert len(vectors) == 3
    assert vectors[0] == pytest.approx([1 / math.sqrt(2), 1 / math.sqrt(2), 0.0, 0.0])


def test_hashing_dense_deterministic_and_normalised() -> None:
    embedder = HashingDenseEmbedder(name="tiny", model_id="fake:tiny", dim=384)
    first = embedder.embed_texts(["hello world"])
    second = embedder.embed_texts(["hello world"])
    assert first == second
    assert len(first[0]) == 384
    assert math.sqrt(sum(value * value for value in first[0])) == pytest.approx(1.0)
    assert embedder.embed_query("hello world") == first[0]


def test_hashing_dense_shared_words_closer() -> None:
    embedder = HashingDenseEmbedder(name="tiny", model_id="fake:tiny", dim=16)
    a = embedder.embed_query("alpha beta gamma")
    b = embedder.embed_query("alpha beta delta")
    c = embedder.embed_query("omega sigma theta")

    def cosine(x, y):
        return sum(left * right for left, right in zip(x, y, strict=True))

    assert cosine(a, b) > cosine(a, c)


def test_hashing_sparse_sorted_bounded() -> None:
    embedder = HashingSparseEmbedder(name="tiny", model_id="fake:tiny", dim=30522)
    (vector,) = embedder.embed_texts(["Tangki Bahan Bakar tangki"])
    assert isinstance(vector, SparseEmbedding)
    assert list(vector.indices) == sorted(set(vector.indices))
    assert all(index < 30522 for index in vector.indices)
    assert all(value > 0 for value in vector.values)


def test_sparse_embedding_validation() -> None:
    with pytest.raises(ValueError, match="sorted and unique"):
        SparseEmbedding(indices=(3, 1), values=(1.0, 1.0))
    with pytest.raises(ValueError, match="same length"):
        SparseEmbedding(indices=(1, 2), values=(1.0,))


def test_api_embedder_stub_not_implemented() -> None:
    embedder = ApiEmbedder(name="openai_small", model_id="text-embedding-3-small", dim=1536)
    with pytest.raises(NotImplementedError, match="not implemented"):
        embedder.embed_texts(["hello"])


def test_bm25_config_defaults() -> None:
    config = SparseConfig()
    assert config.method == "bm25"
    assert config.k1 == 1.2
    assert config.b == 0.75
    assert config.stopwords_clean is True
    assert config.language == "en"
    assert config.tokenize == "word"

    with pytest.raises(ValueError, match="only 'bm25'"):
        SparseConfig(method="tfidf")
    with pytest.raises(ValueError, match="supported language"):
        SparseConfig(language="xx")


def test_tokenize_words_stopwords() -> None:
    assert tokenize_words("The tangki dan bahan bakar") == ["tangki", "dan", "bahan", "bakar"]
    assert tokenize_words("Tangki dan bahan bakar", language="id") == [
        "tangki",
        "bahan",
        "bakar",
    ]
    assert tokenize_words("the tangki", stopwords_clean=False) == ["the", "tangki"]


def test_bm25_requires_fit_for_query() -> None:
    embedder = BM25Embedder()
    with pytest.raises(RuntimeError, match="not fitted"):
        embedder.embed_query("tangki bahan bakar")


def test_bm25_embed_ranks_repeated_terms_first() -> None:
    corpus = [
        "tangki bahan bakar tangki bahan bakar",
        "kapal melaut jauh sekali",
        "mesin kapal besar sekali",
    ]
    embedder = BM25Embedder()
    embedder.fit(corpus)
    vectors = embedder.embed_texts(corpus)
    query = embedder.embed_query("tangki bahan bakar")

    def cosine_sparse(a: SparseEmbedding, b: SparseEmbedding) -> float:
        bmap = dict(zip(b.indices, b.values, strict=True))
        dot = sum(
            value * bmap.get(index, 0.0) for index, value in zip(a.indices, a.values, strict=True)
        )
        norm_a = math.sqrt(sum(value * value for value in a.values))
        norm_b = math.sqrt(sum(value * value for value in b.values))
        return dot / (norm_a * norm_b)

    scores = [cosine_sparse(query, vector) for vector in vectors]
    assert scores[0] > scores[1]
    assert scores[0] > scores[2]
    assert all(index < 30522 for vector in vectors for index in vector.indices)
