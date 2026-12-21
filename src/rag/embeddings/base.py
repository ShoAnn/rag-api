import math
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

EmbedderKind = Literal["dense", "sparse"]
Distance = Literal["cosine", "euclidean", "inner_product"]
DISTANCES = ("cosine", "euclidean", "inner_product")
DenseVector = list[float]

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")


@dataclass(frozen=True)
class SparseEmbedding:
    """Sparse vector as parallel sorted index/value tuples (vocab-sized dim)."""

    indices: tuple[int, ...]
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.indices) != len(self.values):
            raise ValueError("sparse indices and values must have the same length")
        if any(index < 0 for index in self.indices):
            raise ValueError("sparse indices must be non-negative")
        if list(self.indices) != sorted(set(self.indices)):
            raise ValueError("sparse indices must be sorted and unique")
        if any(not math.isfinite(value) for value in self.values):
            raise ValueError("sparse values must be finite")


class Embedder(ABC):
    """Base interface for all embedders.

    Subclasses set ``kind`` and implement ``_embed_texts``; ``embed_texts``
    validates shapes/sizes so a bad backend fails loudly instead of
    writing corrupt vectors.
    """

    kind: EmbedderKind
    # Corpus-fitted embedders (e.g. BM25) set this; the store fits them on
    # all chunk texts before embedding/searching (see rag.store.repository).
    requires_corpus_fit: bool = False

    def __init__(
        self, *, name: str, model_id: str, dim: int, distance: Distance = "cosine"
    ) -> None:
        if not _NAME_RE.match(name):
            raise ValueError(f"invalid embedder name: {name!r}")
        if dim <= 0:
            raise ValueError("dim must be positive")
        if distance not in DISTANCES:
            raise ValueError(f"distance must be one of {DISTANCES}, got {distance!r}")
        self.name = name
        self.model_id = model_id
        self.dim = dim
        self.distance: Distance = distance
        self._fitted = False

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    def fit(self, texts: list[str]) -> None:
        """Optional corpus fitting hook; no-op for stateless embedders."""
        self._fitted = True

    @property
    def table_name(self) -> str:
        return f"emb_{self.name}"

    def embed_texts(self, texts: list[str]) -> list[DenseVector | SparseEmbedding]:
        vectors = self._embed_texts(texts)
        if len(vectors) != len(texts):
            raise ValueError(f"{self.name}: expected {len(texts)} vectors, got {len(vectors)}")
        for vector in vectors:
            self._validate(vector)
        return vectors

    def embed_query(self, text: str) -> DenseVector | SparseEmbedding:
        vectors = self.embed_texts([text])
        if len(vectors) != 1:
            raise ValueError(f"{self.name}: embed_query must return exactly one vector")
        return vectors[0]

    @abstractmethod
    def _embed_texts(self, texts: list[str]) -> list[DenseVector | SparseEmbedding]:
        raise NotImplementedError

    def _validate(self, vector: DenseVector | SparseEmbedding) -> None:
        if self.kind == "dense":
            if not isinstance(vector, list) or len(vector) != self.dim:
                raise ValueError(f"{self.name}: dense vector must have dim {self.dim}")
            if any(not math.isfinite(value) for value in vector):
                raise ValueError(f"{self.name}: dense values must be finite")
        else:
            if not isinstance(vector, SparseEmbedding):
                raise ValueError(f"{self.name}: sparse embedder must return SparseEmbedding")
            if vector.indices and vector.indices[-1] >= self.dim:
                raise ValueError(f"{self.name}: sparse index out of range for dim {self.dim}")
