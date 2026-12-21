import contextlib
import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass, replace
from typing import Any

from rag.embeddings.base import DISTANCES, DenseVector, Embedder

_TOKEN_RE = re.compile(r"\w+")


@dataclass(frozen=True)
class DenseConfig:
    """Configuration for dense embedders. Defaults target Qwen3-Embedding-0.6B."""

    model_id: str = "Qwen/Qwen3-Embedding-0.6B"
    dim: int = 1024
    distance: str = "cosine"
    normalize: bool = True
    prefix: str = ""
    max_length: int = 512
    batch_size: int = 32
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.dim <= 0:
            raise ValueError("dim must be positive")
        if self.distance not in DISTANCES:
            raise ValueError(f"distance must be one of {DISTANCES}, got {self.distance!r}")
        if self.max_length <= 0:
            raise ValueError("max_length must be positive")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")


class DenseEmbedder(Embedder):
    kind = "dense"


def _tokens(text: str) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    return tokens or [text]


def _hash(token: str) -> bytes:
    return hashlib.sha256(token.encode()).digest()


class HashingDenseEmbedder(DenseEmbedder):
    """Deterministic fake dense embedder (signed hashing trick).

    Stand-in for tests/dev, e.g. integration tests that must match a real
    embedder's registry row without loading the model.
    """

    def _embed_texts(self, texts: list[str]) -> list[DenseVector]:
        return [self._embed(text) for text in texts]

    def _embed(self, text: str) -> DenseVector:
        vector = [0.0] * self.dim
        for token, count in Counter(_tokens(text)).items():
            digest = _hash(token)
            bucket = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[bucket] += sign * (1.0 + math.log(count))
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            vector[int.from_bytes(_hash(text)[:4], "little") % self.dim] = 1.0
            return vector
        return [value / norm for value in vector]


class Qwen3Embedder(DenseEmbedder):
    """Qwen/Qwen3-Embedding-0.6B via transformers (lazy-loaded).

    Requires the `local` extra (`uv sync --extra local`: transformers+torch);
    construction alone loads nothing.
    """

    DEFAULT_NAME = "qwen3_embedding_0_6b"

    def __init__(
        self,
        config: DenseConfig | None = None,
        *,
        name: str = DEFAULT_NAME,
        **overrides: Any,
    ) -> None:
        cfg = (
            replace(config or DenseConfig(), **overrides)
            if overrides
            else (config or DenseConfig())
        )
        self.config = cfg
        self._tokenizer: Any = None
        self._model: Any = None
        self._torch: Any = None
        super().__init__(
            name=name,
            model_id=cfg.model_id,
            dim=cfg.dim,
            distance=cfg.distance,  # type: ignore[arg-type]
        )

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as error:
            raise RuntimeError(
                "Qwen3Embedder requires the local extra: uv sync --extra local "
                "(transformers + torch)"
            ) from error
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_id, trust_remote_code=False
        )
        self._model = AutoModel.from_pretrained(self.config.model_id, trust_remote_code=False).to(
            self.config.device
        )
        self._model.eval()
        self._torch = torch

    def _embed_texts(self, texts: list[str]) -> list[DenseVector]:
        self._ensure_loaded()
        prefixed = [f"{self.config.prefix}{text}" for text in texts]
        vectors: list[DenseVector] = []
        for start in range(0, len(prefixed), self.config.batch_size):
            batch = prefixed[start : start + self.config.batch_size]
            inputs = self._tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.config.max_length,
                return_tensors="pt",
            )
            no_grad = self._torch.no_grad() if self._torch is not None else contextlib.nullcontext()
            with no_grad:
                outputs = self._model(**inputs)
            hidden = _to_lists(outputs.last_hidden_state)
            attention = _to_lists(inputs["attention_mask"]) if "attention_mask" in inputs else None
            pooled = self._pool_last_token(hidden, attention)
            if self.config.normalize:
                pooled = [_l2_normalize(vector) for vector in pooled]
            vectors.extend(pooled)
        return vectors

    @staticmethod
    def _pool_last_token(hidden: list, attention: list | None) -> list[DenseVector]:
        pooled = []
        for row_index, sequence in enumerate(hidden):
            if attention is not None:
                last = max(int(sum(attention[row_index])) - 1, 0)
            else:
                last = len(sequence) - 1
            pooled.append([float(value) for value in sequence[last]])
        return pooled


# Backwards-friendly alias
QwenEmbedder = Qwen3Embedder


def _to_lists(value: Any) -> Any:
    return value.tolist() if hasattr(value, "tolist") else value


def _l2_normalize(vector: DenseVector) -> DenseVector:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return vector
    return [value / norm for value in vector]
