"""The single Qwen3 embedding wrapper shared by ingest and query.

Both pipelines must embed through this module so chunks and questions land in the same
vector space. The one intended difference between the two sides is the instruction prefix:
questions get `QUERY_INSTRUCTION`, chunks are embedded as-is (see docs/DATA_CONTRACT.md).

Prompt format: `format_query` builds ``"Instruct: {task}\\nQuery:{question}"`` with no space
after ``Query:``. That matches the prompt the model ships for sentence-transformers and the
Transformers example on the model card, which settles the open point in ADR 001. Only the
task sentence is ours.

The model and its dependencies (sentence-transformers, PyTorch) load on first use. Install
them with ``uv sync --extra dev --extra embeddings``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Protocol

EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"
# Fixed by the schema (chunks.embedding is extensions.vector(1024)).
EMBEDDING_DIM = 1024

QUERY_TASK = "Given a student's question, retrieve the lecture transcript passage that answers it"
QUERY_INSTRUCTION = f"Instruct: {QUERY_TASK}\nQuery:"


class EmbeddingError(RuntimeError):
    """The embedding model could not be loaded or returned unusable vectors."""


class TextEmbedder(Protocol):
    """What both pipelines need from an embedder. Tests can pass a fake."""

    def embed_queries(self, questions: Sequence[str]) -> list[list[float]]: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...


def format_query(question: str) -> str:
    """The exact text the model sees for a question."""
    return QUERY_INSTRUCTION + question


class QwenEmbedder:
    """Qwen3-Embedding-0.6B through sentence-transformers, L2-normalized, 1024 dims.

    Load one instance and reuse it: loading the model takes seconds, embedding one question
    takes milliseconds. `device=None` lets sentence-transformers pick (CUDA, then Apple MPS,
    then CPU).
    """

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL,
        device: str | None = None,
        batch_size: int = 32,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}")
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._model: Any = None

    def embed_queries(self, questions: Sequence[str]) -> list[list[float]]:
        """Embed student questions, with the instruction prefix."""
        return self._encode([format_query(q) for q in questions])

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed chunk text exactly as stored in `chunks.content`, with no prefix."""
        return self._encode(list(texts))

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        # The prefix is already in the text, so pass no prompt and keep the model's own
        # "query" prompt from being applied on top of ours.
        array = model.encode(
            texts,
            prompt=None,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        # The model normalizes too, but renormalizing in float64 makes "L2-normalized" in the
        # contract hold exactly rather than to the model's precision.
        vectors = [_normalize(v) for v in array.tolist()]
        for vector in vectors:
            check_embedding(vector)
        return vectors

    def _load(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise EmbeddingError(
                    "Install embedding dependencies: uv sync --extra dev --extra embeddings"
                ) from exc
            try:
                model = SentenceTransformer(self.model_name, device=self.device)
            except Exception as exc:
                raise EmbeddingError(f"Could not load {self.model_name}: {exc}") from exc
            # The weights default to bfloat16, which loses precision (norms of ~0.998 after
            # the model's own normalization). float32 keeps ingest and query vectors
            # identical in precision on every device.
            self._model = model.float()
        return self._model


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0 or not math.isfinite(norm):
        raise EmbeddingError(f"cannot normalize an embedding with norm {norm}")
    return [x / norm for x in vector]


def check_embedding(vector: Sequence[float]) -> None:
    """Raise unless `vector` fits the schema: 1024 finite values with unit L2 norm."""
    if len(vector) != EMBEDDING_DIM:
        raise EmbeddingError(f"expected {EMBEDDING_DIM} dimensions, got {len(vector)}")
    if not all(math.isfinite(x) for x in vector):
        raise EmbeddingError("embedding contains NaN or infinite values")
    norm = math.sqrt(sum(x * x for x in vector))
    if abs(norm - 1.0) > 1e-3:
        raise EmbeddingError(f"embedding is not L2-normalized (norm {norm:.4f})")
