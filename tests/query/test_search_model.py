"""Retrieval on the sample chunks with the real Qwen3 model, end to end through Postgres.

Needs the embeddings extra (``uv sync --extra dev --extra embeddings``), the model weights
(downloaded on first run), and a database. Skipped otherwise, so CI does not run it.

The questions avoid the chunks' exact wording where they can, so the dense side has to do
real work. Five hand-written chunks are a smoke test, not an evaluation.
"""

from __future__ import annotations

from typing import Any

import psycopg
import pytest

from tests.query.conftest import load_sample_chunks, seed_sample_corpus
from video_search.query.retrieve import RetrievalParams
from video_search.query.search import retrieve

pytest.importorskip("sentence_transformers")

from video_search.common.embeddings import QwenEmbedder  # noqa: E402


@pytest.fixture(scope="module")
def embedder() -> QwenEmbedder:
    return QwenEmbedder()


@pytest.fixture(scope="module")
def chunk_embeddings(embedder: QwenEmbedder) -> dict[str, list[float]]:
    chunks = load_sample_chunks()
    vectors = embedder.embed_documents([c["content"] for c in chunks])
    return {c["key"]: v for c, v in zip(chunks, vectors, strict=True)}


def test_query_and_document_embeddings_differ_only_by_prefix(embedder: QwenEmbedder) -> None:
    [as_query] = embedder.embed_queries(["breadth-first search"])
    [as_document] = embedder.embed_documents(["breadth-first search"])
    assert as_query != as_document


@pytest.mark.parametrize(
    "question, expected",
    [
        ("Where does the professor explain breadth-first search?", "bfs"),
        ("how do you find the shortest route when edges have different costs", "dijkstra"),
        ("what happens when two keys hash to the same slot", "hashing"),
        ("why does caching the answers to subproblems make recursion fast", "dp"),
        ("when is the homework due", "admin"),
    ],
)
def test_natural_questions_retrieve_the_answering_chunk_first(
    db_conn: psycopg.Connection[Any],
    embedder: QwenEmbedder,
    chunk_embeddings: dict[str, list[float]],
    question: str,
    expected: str,
) -> None:
    corpus = seed_sample_corpus(db_conn, chunk_embeddings)
    params = RetrievalParams(index_version_id=corpus.index_version_id, user_id=corpus.student_id)

    result = retrieve(question, embedder, db_conn, params)

    ranked = [c.chunk.chunk_id for c in result.candidates]
    assert ranked[0] == corpus.chunk_ids[expected], [
        c.chunk.content[:40] for c in result.candidates[:3]
    ]
