"""Split timestamped transcripts into chunks before assigning database IDs."""

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class TranscriptSegment:
    """One ASR segment, with a half-open span in integer milliseconds."""

    sequence: int
    start_ms: int
    end_ms: int
    content: str


@dataclass(frozen=True)
class ChunkDraft:
    """Chunk text and its actual span, ready for embedding and persistence."""

    chunk_index: int
    start_ms: int
    end_ms: int
    content: str


def fixed_window_chunks(
    segments: Sequence[TranscriptSegment],
    window_ms: int,
    overlap_ms: int,
) -> list[ChunkDraft]:
    """Group whole ASR segments using time windows anchored at video time zero.

    Windows advance by ``window_ms - overlap_ms``. A segment is included when
    its span overlaps the half-open window; touching a boundary is not overlap.
    Without word timestamps, cutting segment text at an exact time is impossible,
    so crossing segments are included in full in both neighboring windows.
    Output spans cover the included segments and can exceed the nominal window.

    Empty windows are skipped, and the final window stops at the transcript end.
    Inputs must have nonnegative, strictly increasing sequence numbers and
    nondecreasing start times. Overlapping ASR segments are allowed. Segment text
    is preserved verbatim and joined with a single space, in input order.
    """
    if type(window_ms) is not int or type(overlap_ms) is not int:
        raise ValueError("window_ms and overlap_ms must be integer milliseconds")
    if window_ms <= 0 or not 0 <= overlap_ms < window_ms:
        raise ValueError("require window_ms > 0 and 0 <= overlap_ms < window_ms")

    previous_sequence = -1
    previous_start = -1
    for segment in segments:
        if any(
            type(value) is not int for value in (segment.sequence, segment.start_ms, segment.end_ms)
        ):
            raise ValueError("segment sequence and timestamps must be integers")
        if segment.sequence <= previous_sequence or segment.start_ms < previous_start:
            raise ValueError("segments must be in sequence and timestamp order")
        if segment.start_ms < 0 or segment.end_ms <= segment.start_ms:
            raise ValueError("segment spans must satisfy 0 <= start_ms < end_ms")
        if not segment.content.strip():
            raise ValueError("segment content must not be blank")
        previous_sequence = segment.sequence
        previous_start = segment.start_ms

    if not segments:
        return []

    transcript_end = max(segment.end_ms for segment in segments)
    step_ms = window_ms - overlap_ms
    chunks: list[ChunkDraft] = []
    first_candidate = 0
    for window_start in range(0, transcript_end, step_ms):
        window_end = min(window_start + window_ms, transcript_end)
        while first_candidate < len(segments) and segments[first_candidate].end_ms <= window_start:
            first_candidate += 1

        selected: list[TranscriptSegment] = []
        for index in range(first_candidate, len(segments)):
            segment = segments[index]
            if segment.start_ms >= window_end:
                break
            if segment.end_ms > window_start:
                selected.append(segment)

        if selected:
            chunks.append(
                ChunkDraft(
                    chunk_index=len(chunks),
                    start_ms=selected[0].start_ms,
                    end_ms=max(segment.end_ms for segment in selected),
                    content=" ".join(segment.content for segment in selected),
                )
            )
        if window_end == transcript_end:
            break

    return chunks
