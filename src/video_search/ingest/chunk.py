"""Split timestamped transcripts into chunks before assigning database IDs."""

import re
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

    validate_segments(segments)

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
            chunks.append(_draft(selected, len(chunks)))
        if window_end == transcript_end:
            break

    return chunks


def validate_segments(segments: Sequence[TranscriptSegment]) -> None:
    """Validate the timestamped input shared by both chunkers and JSON loading."""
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
        if not isinstance(segment.content, str) or not segment.content.strip():
            raise ValueError("segment content must not be blank")
        previous_sequence = segment.sequence
        previous_start = segment.start_ms


def _draft(segments: Sequence[TranscriptSegment], index: int) -> ChunkDraft:
    return ChunkDraft(
        chunk_index=index,
        start_ms=segments[0].start_ms,
        end_ms=max(segment.end_ms for segment in segments),
        content=" ".join(segment.content for segment in segments),
    )


_SENTENCE_END = re.compile(r"[.!?][\"'’”\)\]]*\s*$")
_ABBREVIATION_END = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|vs|etc|e\.g|i\.e)\.$", re.I)


def sentence_aligned_chunks(
    segments: Sequence[TranscriptSegment],
    target_words: int,
) -> list[ChunkDraft]:
    """Pack sentence-aligned groups up to a soft whitespace-word target.

    Accumulate complete ASR segments until terminal punctuation (. ! ?) appears
    at a segment end. Common abbreviations do not close a sentence. All sentences
    inside a single segment stay together: there are no word timestamps to split
    them reliably. Unpunctuated text through EOF is one unfinished sentence.

    Greedily pack these groups without exceeding target_words, except when a
    single group itself exceeds it. Never split or discard that group. No overlap
    is added. Text is joined exactly as in fixed_window_chunks. Punctuation-based
    sentence detection is a heuristic, not linguistic or topic segmentation.
    """
    if type(target_words) is not int or target_words <= 0:
        raise ValueError("target_words must be a positive integer")
    validate_segments(segments)
    sentences: list[list[TranscriptSegment]] = []
    sentence: list[TranscriptSegment] = []
    for segment in segments:
        sentence.append(segment)
        text = segment.content.strip().rstrip("\"'’”)]")
        if _SENTENCE_END.search(segment.content) and not _ABBREVIATION_END.search(text):
            sentences.append(sentence)
            sentence = []
    if sentence:
        sentences.append(sentence)

    chunks: list[ChunkDraft] = []
    pending: list[TranscriptSegment] = []
    pending_words = 0
    for sentence in sentences:
        words = sum(len(segment.content.split()) for segment in sentence)
        if pending and pending_words + words > target_words:
            chunks.append(_draft(pending, len(chunks)))
            pending = []
            pending_words = 0
        pending.extend(sentence)
        pending_words += words
    if pending:
        chunks.append(_draft(pending, len(chunks)))
    return chunks
