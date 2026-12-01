"""search_chunks() called from Python against a real Postgres, with fake one-hot embeddings.

These check the plumbing: arguments reach the SQL function, rows come back as Candidates
with the right chunks, and each filter and switch does what it says. Skipped without a DB.
"""

from __future__ import annotations

from typing import Any

import psycopg
import pytest

from tests.query.conftest import SampleCorpus, load_sample_chunks, topic_embedding
from video_search.query.retrieve import RetrievalParams, search_chunks

# A word in no sample chunk, so the lexical branch matches nothing.
NO_LEXICAL_MATCH = "xylophone"


def _params(corpus: SampleCorpus, **overrides: Any) -> RetrievalParams:
    base: dict[str, Any] = {
        "index_version_id": corpus.index_version_id,
        "user_id": corpus.student_id,
    }
    return RetrievalParams(**(base | overrides))


def test_dense_only_match_returns_the_nearest_chunk_with_its_fields(
    db_conn: psycopg.Connection[Any], fake_corpus: SampleCorpus
) -> None:
    candidates = search_chunks(
        db_conn, NO_LEXICAL_MATCH, topic_embedding("dijkstra"), _params(fake_corpus)
    )

    top = candidates[0]
    expected = next(c for c in load_sample_chunks() if c["key"] == "dijkstra")
    assert top.chunk.chunk_id == fake_corpus.chunk_ids["dijkstra"]
    assert top.chunk.video_id == fake_corpus.video_ids["graphs"]
    assert (top.chunk.start_ms, top.chunk.end_ms) == (expected["start_ms"], expected["end_ms"])
    assert top.chunk.content == expected["content"]
    assert top.dense_rank == 1
    assert top.lexical_rank is None
    assert top.rrf_score == pytest.approx(1 / (60 + 1))
    assert all(c.lexical_rank is None for c in candidates)


def test_lexical_branch_finds_exact_terms(
    db_conn: psycopg.Connection[Any], fake_corpus: SampleCorpus
) -> None:
    # Embedding points at merge sort; the text names a term only the hashing chunk has.
    candidates = search_chunks(
        db_conn, "collision", topic_embedding("mergesort"), _params(fake_corpus)
    )

    by_id = {c.chunk.chunk_id: c for c in candidates}
    hashing = by_id[fake_corpus.chunk_ids["hashing"]]
    assert hashing.lexical_rank == 1
    assert [c for c in candidates if c.lexical_rank is not None] == [hashing]


def test_fusion_ranks_a_chunk_found_by_both_branches_first(
    db_conn: psycopg.Connection[Any], fake_corpus: SampleCorpus
) -> None:
    # Dense favors bfs; lexically "queue" appears in bfs, dfs, and dijkstra.
    candidates = search_chunks(db_conn, "queue", topic_embedding("bfs"), _params(fake_corpus))

    top = candidates[0]
    assert top.chunk.chunk_id == fake_corpus.chunk_ids["bfs"]
    assert top.dense_rank == 1 and top.lexical_rank is not None
    scores = [c.rrf_score for c in candidates]
    assert scores == sorted(scores, reverse=True)


def test_user_scope_excludes_other_users_chunks(
    db_conn: psycopg.Connection[Any], fake_corpus: SampleCorpus
) -> None:
    other_bfs = fake_corpus.chunk_ids["other_bfs"]
    embedding = topic_embedding("bfs")

    scoped = search_chunks(db_conn, "breadth-first search", embedding, _params(fake_corpus))
    unscoped = search_chunks(
        db_conn, "breadth-first search", embedding, _params(fake_corpus, user_id=None)
    )

    assert other_bfs not in {c.chunk.chunk_id for c in scoped}
    # The test connects as postgres, which bypasses RLS, so without user_id it sees both.
    assert other_bfs in {c.chunk.chunk_id for c in unscoped}


def test_row_level_security_limits_an_authenticated_user_to_their_own_chunks(
    db_conn: psycopg.Connection[Any], fake_corpus: SampleCorpus
) -> None:
    with db_conn.cursor() as cur:
        cur.execute("set local role authenticated")
        cur.execute(
            "select set_config('request.jwt.claims', %s, true)",
            (f'{{"sub": "{fake_corpus.other_id}", "role": "authenticated"}}',),
        )

    candidates = search_chunks(
        db_conn,
        "breadth-first search",
        topic_embedding("bfs"),
        _params(fake_corpus, user_id=None),
    )

    assert [c.chunk.chunk_id for c in candidates] == [fake_corpus.chunk_ids["other_bfs"]]


def test_video_filter_and_match_count(
    db_conn: psycopg.Connection[Any], fake_corpus: SampleCorpus
) -> None:
    structures = fake_corpus.video_ids["structures"]
    candidates = search_chunks(
        db_conn,
        NO_LEXICAL_MATCH,
        topic_embedding("bfs"),
        _params(fake_corpus, video_ids=[structures], match_count=3),
    )

    assert len(candidates) == 3
    assert {c.chunk.video_id for c in candidates} == {structures}


def test_lexical_match_all_requires_every_term(
    db_conn: psycopg.Connection[Any], fake_corpus: SampleCorpus
) -> None:
    question = "where is merge sort compared with dijkstra"
    embedding = topic_embedding("bst")

    any_term = search_chunks(db_conn, question, embedding, _params(fake_corpus))
    all_terms = search_chunks(
        db_conn, question, embedding, _params(fake_corpus, lexical_match_all=True)
    )

    lexical_any = {c.chunk.chunk_id for c in any_term if c.lexical_rank is not None}
    assert {fake_corpus.chunk_ids["mergesort"], fake_corpus.chunk_ids["dijkstra"]} <= lexical_any
    assert all(c.lexical_rank is None for c in all_terms)
