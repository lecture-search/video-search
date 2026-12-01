"""Fixtures for query tests that need a Postgres with the project's migrations applied.

The database tests use $DATABASE_URL (default: the local `supabase start` database) and are
skipped when it can't be reached, e.g. in CI. Each test seeds tests/fixtures/sample_chunks.json
inside a transaction that is rolled back afterwards, so nothing is left in the database.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import psycopg
import pytest

from video_search.common.embeddings import EMBEDDING_DIM
from video_search.query.retrieve import _vector_literal

LOCAL_DATABASE_URL = "postgresql://postgres:postgres@127.0.0.1:54322/postgres"
SAMPLE_CHUNKS = Path(__file__).parents[1] / "fixtures" / "sample_chunks.json"


def load_sample_chunks() -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = json.loads(SAMPLE_CHUNKS.read_text())["chunks"]
    return chunks


def one_hot(index: int) -> list[float]:
    """A unit vector along one axis, so dense similarity is fully under the test's control."""
    vector = [0.0] * EMBEDDING_DIM
    vector[index] = 1.0
    return vector


def topic_embedding(key: str) -> list[float]:
    """Fake embedding for a sample chunk: its own axis. other_bfs shares bfs's axis."""
    keys = [c["key"] for c in load_sample_chunks()]
    return one_hot(keys.index("bfs" if key == "other_bfs" else key))


@dataclass(frozen=True)
class SampleCorpus:
    index_version_id: int
    student_id: UUID
    other_id: UUID
    video_ids: dict[str, UUID]
    chunk_ids: dict[str, int]


@pytest.fixture
def db_conn() -> Iterator[psycopg.Connection[Any]]:
    url = os.environ.get("DATABASE_URL", LOCAL_DATABASE_URL)
    try:
        conn = psycopg.connect(url, connect_timeout=2)
    except psycopg.OperationalError as exc:
        pytest.skip(f"no database at DATABASE_URL ({exc.__class__.__name__}); run supabase start")
    try:
        yield conn
    finally:
        conn.rollback()
        conn.close()


def seed_sample_corpus(
    conn: psycopg.Connection[Any], embeddings: dict[str, Sequence[float]]
) -> SampleCorpus:
    """Insert two users, three videos, a fresh (inactive) index version, and the sample chunks."""
    data = json.loads(SAMPLE_CHUNKS.read_text())
    owners = {"student": uuid4(), "other": uuid4()}
    with conn.cursor() as cur:
        for user_id in owners.values():
            cur.execute("insert into auth.users (id) values (%s)", (user_id,))
        cur.execute(
            """
            insert into index_versions (name, chunker, embedding_model, embedding_dim)
            values (%s, 'test_fixture', 'test', %s) returning id
            """,
            (f"test-{uuid4()}", EMBEDDING_DIM),
        )
        row = cur.fetchone()
        assert row is not None
        version_id = row[0]

        video_ids: dict[str, UUID] = {}
        for video in data["videos"]:
            cur.execute(
                """
                insert into videos (user_id, title, storage_path, status)
                values (%s, %s, %s, 'ready') returning id
                """,
                (owners[video["owner"]], video["title"], f"test/{video['key']}.mp4"),
            )
            row = cur.fetchone()
            assert row is not None
            video_ids[video["key"]] = row[0]
        owner_of = {v["key"]: owners[v["owner"]] for v in data["videos"]}

        chunk_ids: dict[str, int] = {}
        for chunk in data["chunks"]:
            cur.execute(
                """
                insert into chunks (video_id, user_id, index_version_id, chunk_index,
                                    start_ms, end_ms, content, embedding)
                values (%s, %s, %s, %s, %s, %s, %s, %s::extensions.vector) returning id
                """,
                (
                    video_ids[chunk["video"]],
                    owner_of[chunk["video"]],
                    version_id,
                    chunk["chunk_index"],
                    chunk["start_ms"],
                    chunk["end_ms"],
                    chunk["content"],
                    _vector_literal(embeddings[chunk["key"]]),
                ),
            )
            row = cur.fetchone()
            assert row is not None
            chunk_ids[chunk["key"]] = row[0]

    return SampleCorpus(
        index_version_id=version_id,
        student_id=owners["student"],
        other_id=owners["other"],
        video_ids=video_ids,
        chunk_ids=chunk_ids,
    )


@pytest.fixture
def fake_corpus(db_conn: psycopg.Connection[Any]) -> SampleCorpus:
    """Sample chunks with one-hot fake embeddings (see `topic_embedding`)."""
    keys = [c["key"] for c in load_sample_chunks()]
    return seed_sample_corpus(db_conn, {k: topic_embedding(k) for k in keys})
