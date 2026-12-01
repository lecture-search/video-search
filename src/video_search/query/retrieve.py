"""Hybrid retrieval: call the `search_chunks()` SQL function and parse its candidates.

Dense retrieval, Postgres full-text retrieval (ts_rank_cd, not BM25), and reciprocal rank
fusion all run inside `search_chunks()` (see supabase/migrations/). This module only builds
the call and turns rows into `Candidate`s; it never reimplements retrieval in Python.

Row-level security applies to whatever role the connection runs as. A direct connection as
the `postgres` user bypasses RLS, so scope it with `RetrievalParams.user_id` (the eval
harness does this). End-user requests will need the API to run as the user's role.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from psycopg import Connection

from video_search.common.embeddings import check_embedding
from video_search.common.schema import Chunk

# search_chunks() pins hnsw.ef_search = 200 and asks each branch for match_count * 2 rows,
# so a larger match_count would be silently capped by the index scan.
MAX_MATCH_COUNT = 100


@dataclass(frozen=True)
class RetrievalParams:
    """Arguments to `search_chunks()`. Defaults match the SQL function's defaults.

    Leaving `index_version_id` as None searches the active index version. `user_id` and
    `video_ids` narrow the search on top of whatever RLS allows.
    """

    match_count: int = 50
    rrf_k: int = 60
    dense_weight: float = 1.0
    lexical_weight: float = 1.0
    index_version_id: int | None = None
    user_id: UUID | None = None
    video_ids: Sequence[UUID] | None = None
    lexical_match_all: bool = False

    def __post_init__(self) -> None:
        if not 1 <= self.match_count <= MAX_MATCH_COUNT:
            raise ValueError(
                f"match_count must be between 1 and {MAX_MATCH_COUNT}, got {self.match_count}"
            )
        if self.rrf_k < 1:
            raise ValueError(f"rrf_k must be at least 1, got {self.rrf_k}")
        if self.dense_weight < 0 or self.lexical_weight < 0:
            raise ValueError("fusion weights must be non-negative")


@dataclass(frozen=True)
class Candidate:
    """One fused candidate, before reranking.

    The ranks are 1-based positions in each branch's list, or None when the chunk did not
    make that branch's list. Keeping them lets the eval separate what each branch found.
    """

    chunk: Chunk
    dense_rank: int | None
    lexical_rank: int | None
    rrf_score: float


_SEARCH_SQL = """
select chunk_id, out_video_id, out_start_ms, out_end_ms, out_content,
       dense_rank, lexical_rank, rrf_score
from public.search_chunks(
  p_query_text        => %(query_text)s,
  p_query_embedding   => %(query_embedding)s::extensions.vector,
  p_match_count       => %(match_count)s,
  p_rrf_k             => %(rrf_k)s,
  p_dense_weight      => %(dense_weight)s,
  p_lexical_weight    => %(lexical_weight)s,
  p_index_version_id  => %(index_version_id)s::smallint,
  p_user_id           => %(user_id)s::uuid,
  p_video_ids         => %(video_ids)s::uuid[],
  p_lexical_match_all => %(lexical_match_all)s
)
"""


def search_chunks(
    conn: Connection[Any],
    query_text: str,
    query_embedding: Sequence[float],
    params: RetrievalParams | None = None,
) -> list[Candidate]:
    """Run hybrid retrieval and return up to `params.match_count` candidates, best first.

    `query_embedding` must come from `QwenEmbedder.embed_queries` (or match it: 1024
    L2-normalized values). `query_text` is the raw question, without the instruction prefix,
    since it feeds the full-text branch.
    """
    params = params or RetrievalParams()
    if not query_text.strip():
        raise ValueError("query_text is empty")
    check_embedding(query_embedding)

    args = {
        "query_text": query_text,
        "query_embedding": _vector_literal(query_embedding),
        "match_count": params.match_count,
        "rrf_k": params.rrf_k,
        "dense_weight": params.dense_weight,
        "lexical_weight": params.lexical_weight,
        "index_version_id": params.index_version_id,
        "user_id": params.user_id,
        "video_ids": list(params.video_ids) if params.video_ids is not None else None,
        "lexical_match_all": params.lexical_match_all,
    }
    with conn.cursor() as cur:
        cur.execute(_SEARCH_SQL, args)
        rows = cur.fetchall()
    return [_candidate(row) for row in rows]


def _candidate(row: Sequence[Any]) -> Candidate:
    chunk_id, video_id, start_ms, end_ms, content, dense_rank, lexical_rank, score = row
    return Candidate(
        chunk=Chunk(
            chunk_id=chunk_id,
            video_id=video_id,
            start_ms=start_ms,
            end_ms=end_ms,
            content=content,
        ),
        dense_rank=dense_rank,
        lexical_rank=lexical_rank,
        rrf_score=float(score),
    )


def _vector_literal(vector: Sequence[float]) -> str:
    """pgvector's text format, e.g. '[0.1,0.2]'. repr keeps full float precision."""
    return "[" + ",".join(repr(float(x)) for x in vector) + "]"
