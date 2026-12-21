from rag.embeddings.base import DenseVector
from rag.embeddings.dense import DenseEmbedder, HashingDenseEmbedder


class ApiEmbedder(DenseEmbedder):
    """Base for hosted dense embedders (e.g. OpenAI).

    Real backend not wired yet; ``FakeApiEmbedder`` stands in for tests/dev.
    """

    def _embed_texts(self, texts: list[str]) -> list[DenseVector]:
        raise NotImplementedError(
            f"{self.name} ({self.model_id}): API embedder backend not implemented yet"
        )


class FakeApiEmbedder(HashingDenseEmbedder):
    """Deterministic stand-in for an API embedder of the same shape/dim."""
