"""Retrieval metrics for the eval harness: recall@k and MRR.

A returned chunk counts as a hit when jumping to its start lands the user close to where
the gold answer begins. Only the chunk's start matters, because that is where the player
jumps; the user never sees where a chunk ends. See `is_hit` for the exact rule.

The metrics work in two steps: `first_hit_rank` reduces each query's ranked results to the
rank of its first hit, and `recall_at_k` / `mean_reciprocal_rank` aggregate those ranks
over all queries.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID

from video_search.common.schema import Chunk, Hit


@dataclass(frozen=True)
class GoldSpan:
    """The labeled answer to one query: the span [start_ms, end_ms) of one video.

    Labels in queries.jsonl name the video by `external_ref`; the harness resolves that to
    the database `video_id` before building a GoldSpan.
    """

    video_id: UUID
    start_ms: int
    end_ms: int

    def __post_init__(self) -> None:
        if not 0 <= self.start_ms < self.end_ms:
            raise ValueError(
                f"gold span needs 0 <= start_ms < end_ms, got [{self.start_ms}, {self.end_ms})"
            )


@dataclass(frozen=True)
class StartTolerance:
    """How far a chunk's start may fall from the gold start and still count as a hit.

    The window is asymmetric on purpose. Landing a little early only costs the user a few
    seconds of watching forward, while landing late skips the beginning of the answer.
    """

    before_ms: int
    after_ms: int

    def __post_init__(self) -> None:
        if self.before_ms < 0 or self.after_ms < 0:
            raise ValueError(
                f"tolerances must be non-negative, got before_ms={self.before_ms}, "
                f"after_ms={self.after_ms}"
            )


def is_hit(chunk: Chunk, gold: GoldSpan, tolerance: StartTolerance) -> bool:
    """Whether jumping to `chunk.start_ms` lands the user at the gold answer.

    The chunk must come from the gold video and start within
    [gold.start_ms - before_ms, gold.start_ms + after_ms], inclusive. A start at or after
    `gold.end_ms` is always a miss, even when `after_ms` would allow it, because the user
    would land after the answer is over.
    """
    if chunk.video_id != gold.video_id:
        return False
    earliest = gold.start_ms - tolerance.before_ms
    latest = gold.start_ms + tolerance.after_ms
    return earliest <= chunk.start_ms <= latest and chunk.start_ms < gold.end_ms


def first_hit_rank(hits: Sequence[Hit], gold: GoldSpan, tolerance: StartTolerance) -> int | None:
    """The 1-based rank of the first hit in a ranked result list, or None if none hits.

    Pass the list exactly as it would be shown to the user. Truncating it first (e.g. to
    the top 5) is how to get metrics for that cutoff.
    """
    for rank, hit in enumerate(hits, start=1):
        if is_hit(hit.chunk, gold, tolerance):
            return rank
    return None


def recall_at_k(ranks: Sequence[int | None], k: int) -> float:
    """The fraction of queries whose first hit is in the top k.

    `ranks` holds one `first_hit_rank` result per query.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    _check_ranks(ranks)
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def mean_reciprocal_rank(ranks: Sequence[int | None]) -> float:
    """The mean over queries of 1 / rank of the first hit, counting a query with no hit as 0.

    `ranks` holds one `first_hit_rank` result per query.
    """
    _check_ranks(ranks)
    return sum(1 / r for r in ranks if r is not None) / len(ranks)


def _check_ranks(ranks: Sequence[int | None]) -> None:
    if not ranks:
        raise ValueError("need at least one query")
    bad = [r for r in ranks if r is not None and r < 1]
    if bad:
        raise ValueError(f"ranks are 1-based, got {bad}")
