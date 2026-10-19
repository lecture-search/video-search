"""Shared contract between ingest and query. Changes here need review from both owners."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    video_id: str
    start_s: float
    end_s: float
    text: str


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


@dataclass(frozen=True)
class IndexManifest:
    """Written by ingest next to each index; query refuses indexes that don't match its config."""

    embedding_model: str
    embedding_dim: int
    chunking_strategy: str
    chunk_params: dict
    created_at: str
