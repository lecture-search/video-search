"""End-to-end query entry point: question -> embedding -> hybrid retrieval candidates.

Reranking is not wired in yet; `retrieve` returns the fused candidates from
`search_chunks()`. Each stage is timed separately so the eval can report what it costs.

Run ``python -m video_search.query.search --help`` to search from the command line.
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import psycopg
from psycopg import Connection

from video_search.common.embeddings import QwenEmbedder, TextEmbedder
from video_search.query.retrieve import Candidate, RetrievalParams, search_chunks


@dataclass(frozen=True)
class StageTimings:
    """Wall-clock milliseconds spent in each stage of one query."""

    embed_ms: float
    retrieve_ms: float

    @property
    def total_ms(self) -> float:
        return self.embed_ms + self.retrieve_ms


@dataclass(frozen=True)
class RetrievalResult:
    question: str
    candidates: list[Candidate]
    timings: StageTimings


def retrieve(
    question: str,
    embedder: TextEmbedder,
    conn: Connection[Any],
    params: RetrievalParams | None = None,
) -> RetrievalResult:
    """Embed `question` and fetch hybrid-retrieval candidates for it."""
    question = question.strip()
    if not question:
        raise ValueError("question is empty")

    start = time.perf_counter()
    [embedding] = embedder.embed_queries([question])
    embedded = time.perf_counter()
    candidates = search_chunks(conn, question, embedding, params)
    done = time.perf_counter()

    return RetrievalResult(
        question=question,
        candidates=candidates,
        timings=StageTimings(
            embed_ms=(embedded - start) * 1000, retrieve_ms=(done - embedded) * 1000
        ),
    )


def _format_ms(ms: int) -> str:
    seconds = ms // 1000
    return f"{seconds // 3600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Search indexed lectures from the terminal.")
    parser.add_argument("question")
    parser.add_argument("--top", type=int, default=5, help="results to print (default 5)")
    parser.add_argument("--match-count", type=int, default=50)
    parser.add_argument("--user-id", type=UUID, help="only search this user's lectures")
    parser.add_argument("--index-version-id", type=int, help="default: the active version")
    parser.add_argument("--lexical-match-all", action="store_true")
    parser.add_argument(
        "--database-url",
        default=os.environ.get("DATABASE_URL"),
        help="Postgres URL (default: $DATABASE_URL)",
    )
    args = parser.parse_args(argv)
    if not args.database_url:
        parser.error("set DATABASE_URL or pass --database-url")

    params = RetrievalParams(
        match_count=args.match_count,
        user_id=args.user_id,
        index_version_id=args.index_version_id,
        lexical_match_all=args.lexical_match_all,
    )
    embedder = QwenEmbedder()
    embedder.embed_queries(["warm up"])  # keep model loading out of the timed query
    with psycopg.connect(args.database_url) as conn:
        result = retrieve(args.question, embedder, conn, params)

    for rank, c in enumerate(result.candidates[: args.top], start=1):
        print(
            f"{rank}. [{_format_ms(c.chunk.start_ms)}] video {c.chunk.video_id}  "
            f"rrf={c.rrf_score:.4f} dense#{c.dense_rank} lexical#{c.lexical_rank}"
        )
        print(f"   {c.chunk.content[:200]}")
    t = result.timings
    print(
        f"\n{len(result.candidates)} candidates; embed {t.embed_ms:.0f} ms, "
        f"retrieve {t.retrieve_ms:.0f} ms"
    )


if __name__ == "__main__":
    main()
