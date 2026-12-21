import math
import re
from collections import Counter
from dataclasses import dataclass, replace
from typing import Any

from rag.embeddings.base import Embedder, SparseEmbedding
from rag.embeddings.dense import _hash, _tokens

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)

_LANGUAGE_ALIASES = {"english": "en", "indonesian": "id", "bahasa": "id"}

_STOPWORDS: dict[str, frozenset[str]] = {
    "en": frozenset(
        "the a an and or of to in is are was were be been being it its this that these those "  # noqa: SIM905
        "as at by for with on from into over under after before between through during each "
        "other more most also than then so such no nor not only own same too very can will "
        "just should now i you he she we they me him her us them my your his our their what "
        "which who whom when where why how all any both few many much".split()
    ),
    "id": frozenset(
        "yang dan di ke dari untuk dengan adalah ini itu pada sebagai tidak akan juga atau "  # noqa: SIM905
        "karena oleh dalam atas antara setelah sebelum tentang seperti lebih sangat dapat "
        "harus bisa sudah sedang telah ada adalah ialah yakni yaitu tersebut tersebutlah "
        "kami kita saya anda dia mereka kami kita pun lah kah para bagi menuju hingga sampai".split()
    ),
}


def normalize_language(language: str) -> str:
    code = language.lower().replace("-", "_").split("_")[0]
    return _LANGUAGE_ALIASES.get(code, code)


def tokenize_words(text: str, *, language: str = "en", stopwords_clean: bool = True) -> list[str]:
    """Default tokenizer: lowercase word tokens, optional stopword removal."""
    words = _WORD_RE.findall(text.lower())
    if stopwords_clean:
        stopwords = _STOPWORDS.get(normalize_language(language), frozenset())
        cleaned = [word for word in words if word not in stopwords]
        if cleaned:
            return cleaned
    return words or _tokens(text)


@dataclass(frozen=True)
class SparseConfig:
    """Configuration for sparse embedders. BM25 is the only method."""

    method: str = "bm25"
    k1: float = 1.2
    b: float = 0.75
    stopwords_clean: bool = True
    language: str = "en"
    tokenize: str = "word"
    dim: int = 30522

    def __post_init__(self) -> None:
        object.__setattr__(self, "language", normalize_language(self.language))
        if self.method != "bm25":
            raise ValueError(f"unsupported sparse method {self.method!r}: only 'bm25' is supported")
        if self.tokenize != "word":
            raise ValueError(f"unsupported tokenizer {self.tokenize!r}: only 'word' is supported")
        if self.k1 <= 0:
            raise ValueError("k1 must be positive")
        if not 0.0 <= self.b <= 1.0:
            raise ValueError("b must be between 0 and 1")
        if self.dim <= 0:
            raise ValueError("dim must be positive")
        if self.stopwords_clean and self.language not in _STOPWORDS:
            raise ValueError(
                f"stopwords_clean requires a supported language {sorted(_STOPWORDS)}, "
                f"got {self.language!r}"
            )


class SparseEmbedder(Embedder):
    kind = "sparse"


class BM25Embedder(SparseEmbedder):
    """BM25 sparse embedder: corpus-fitted IDF + BM25 TF saturation.

    Tokens are hashed into a `dim`-sized vocabulary (collisions merge).
    Requires `fit(corpus_texts)` before `embed_query` (the store layer does
    this from the chunks table); `embed_texts` on an unfitted embedder fits
    on the given texts, treating them as the corpus.
    """

    requires_corpus_fit = True
    DEFAULT_NAME = "bm25"

    def __init__(
        self,
        config: SparseConfig | None = None,
        *,
        name: str = DEFAULT_NAME,
        **overrides: Any,
    ) -> None:
        cfg = (
            replace(config or SparseConfig(), **overrides)
            if overrides
            else (config or SparseConfig())
        )
        self.config = cfg
        self._idf: dict[str, float] = {}
        self._avgdl = 1.0
        self._num_docs = 0
        model_id = (
            f"bm25(k1={cfg.k1},b={cfg.b},language={cfg.language},"
            f"stopwords_clean={cfg.stopwords_clean})"
        )
        super().__init__(name=name, model_id=model_id, dim=cfg.dim, distance="cosine")

    def _tokenize(self, text: str) -> list[str]:
        return tokenize_words(
            text, language=self.config.language, stopwords_clean=self.config.stopwords_clean
        )

    def fit(self, texts: list[str]) -> None:
        documents = [self._tokenize(text) for text in texts]
        self._num_docs = len(documents)
        if documents:
            self._avgdl = sum(len(doc) for doc in documents) / len(documents) or 1.0
        else:
            self._avgdl = 1.0
        df: Counter[str] = Counter()
        for document in documents:
            df.update(set(document))
        n = self._num_docs
        self._idf = {
            token: math.log(1.0 + (n - freq + 0.5) / (freq + 0.5)) for token, freq in df.items()
        }
        self._fitted = True

    def _embed_texts(self, texts: list[str]) -> list[SparseEmbedding]:
        if not self.is_fitted:
            self.fit(texts)
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> SparseEmbedding:
        if not self.is_fitted:
            raise RuntimeError(
                f"{self.name} embedder is not fitted: fit it on the corpus first "
                "(the store layer does this via fit_embedder)"
            )
        return self._embed(text)

    def _embed(self, text: str) -> SparseEmbedding:
        tokens = self._tokenize(text)
        counts = Counter(tokens)
        doc_len = len(tokens)
        weights: dict[int, float] = {}
        for token, tf in counts.items():
            bucket = int.from_bytes(_hash(token)[:4], "little") % self.dim
            weights[bucket] = weights.get(bucket, 0.0) + self._bm25_weight(token, tf, doc_len)
        indices = tuple(sorted(weights))
        return SparseEmbedding(indices=indices, values=tuple(weights[i] for i in indices))

    def _bm25_weight(self, token: str, tf: int, doc_len: int) -> float:
        cfg = self.config
        idf = self._idf.get(token, self._default_idf())
        norm = 1.0 - cfg.b + cfg.b * (doc_len / self._avgdl if self._avgdl else 0.0)
        return idf * (tf * (cfg.k1 + 1.0)) / (tf + cfg.k1 * norm)

    def _default_idf(self) -> float:
        return math.log(1.0 + (self._num_docs + 0.5) / 0.5)


class HashingSparseEmbedder(SparseEmbedder):
    """Deterministic fake sparse embedder (legacy stand-in for tests)."""

    def _embed_texts(self, texts: list[str]) -> list[SparseEmbedding]:
        return [self._embed(text) for text in texts]

    def _embed(self, text: str) -> SparseEmbedding:
        counts: Counter[int] = Counter()
        for token in _tokens(text):
            bucket = int.from_bytes(_hash(token)[:4], "little") % self.dim
            counts[bucket] += 1
        indices = tuple(sorted(counts))
        values = tuple(1.0 + math.log(counts[index]) for index in indices)
        return SparseEmbedding(indices=indices, values=values)
