"""Unit tests for the query path that need neither a database nor the embedding model."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import pytest

from video_search.common.embeddings import (
    EMBEDDING_DIM,
    QUERY_INSTRUCTION,
    EmbeddingError,
    check_embedding,
    format_query,
)
from video_search.query import search as search_module
from video_search.query.retrieve import RetrievalParams, _vector_literal, search_chunks


def unit(index: int = 0) -> list[float]:
    vector = [0.0] * EMBEDDING_DIM
    vector[index] = 1.0
    return vector


def test_query_prefix_follows_the_model_prompt_format() -> None:
    assert QUERY_INSTRUCTION.startswith("Instruct: ")
    assert QUERY_INSTRUCTION.endswith("\nQuery:")
    # No space after "Query:", matching the prompt the model ships with.
    assert format_query("what is BFS?") == QUERY_INSTRUCTION + "what is BFS?"


@pytest.mark.parametrize(
    "vector, message",
    [
        ([1.0] + [0.0] * 10, "dimensions"),
        ([math.nan] + [0.0] * (EMBEDDING_DIM - 1), "NaN"),
        ([2.0] + [0.0] * (EMBEDDING_DIM - 1), "normalized"),
    ],
)
def test_check_embedding_rejects_vectors_the_schema_cannot_use(
    vector: list[float], message: str
) -> None:
    with pytest.raises(EmbeddingError, match=message):
        check_embedding(vector)


def test_check_embedding_accepts_a_unit_vector() -> None:
    check_embedding([1 / math.sqrt(2), 1 / math.sqrt(2)] + [0.0] * (EMBEDDING_DIM - 2))


def test_vector_literal_round_trips_floats() -> None:
    literal = _vector_literal([0.1, -2.5e-7, 1.0])
    assert literal == "[0.1,-2.5e-07,1.0]"
    assert [float(x) for x in literal.strip("[]").split(",")] == [0.1, -2.5e-7, 1.0]


@pytest.mark.parametrize(
    "kwargs",
    [{"match_count": 0}, {"match_count": 101}, {"rrf_k": 0}, {"dense_weight": -1.0}],
)
def test_retrieval_params_reject_bad_values(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        RetrievalParams(**kwargs)


def test_search_chunks_validates_before_touching_the_connection() -> None:
    with pytest.raises(ValueError, match="empty"):
        search_chunks(None, "  ", unit())  # type: ignore[arg-type]
    with pytest.raises(EmbeddingError):
        search_chunks(None, "bfs", [1.0, 0.0])  # type: ignore[arg-type]


class RecordingEmbedder:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def embed_queries(self, questions: Sequence[str]) -> list[list[float]]:
        self.queries.extend(questions)
        return [unit() for _ in questions]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        raise AssertionError("the query path must not embed questions as documents")


def test_retrieve_embeds_the_question_and_passes_the_raw_text_to_sql(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[Any, ...]] = []

    def fake_search_chunks(*args: Any) -> list[Any]:
        calls.append(args)
        return []

    monkeypatch.setattr(search_module, "search_chunks", fake_search_chunks)
    embedder = RecordingEmbedder()
    params = RetrievalParams(match_count=10)

    result = search_module.retrieve("  where is BFS explained? ", embedder, "conn", params)  # type: ignore[arg-type]

    assert embedder.queries == ["where is BFS explained?"]
    assert calls == [("conn", "where is BFS explained?", unit(), params)]
    assert result.candidates == []
    assert result.timings.embed_ms >= 0 and result.timings.retrieve_ms >= 0
    assert result.timings.total_ms == result.timings.embed_ms + result.timings.retrieve_ms


def test_retrieve_rejects_an_empty_question() -> None:
    with pytest.raises(ValueError, match="empty"):
        search_module.retrieve("   ", RecordingEmbedder(), None)  # type: ignore[arg-type]
