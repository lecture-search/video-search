"""Shared contract between ingest and query. Changes here need review from both owners."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID


@dataclass(frozen=True)
class Chunk:
    """One row of the chunks table. Times are integer ms; a span is [start_ms, end_ms)."""

    chunk_id: int
    video_id: UUID
    start_ms: int
    end_ms: int
    content: str


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
