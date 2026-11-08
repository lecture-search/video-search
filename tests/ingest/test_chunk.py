import pytest

from video_search.ingest.chunk import ChunkDraft, TranscriptSegment, fixed_window_chunks


def test_empty_transcript():
    assert fixed_window_chunks([], 60_000, 15_000) == []


def test_short_transcript_preserves_actual_span_and_text():
    segments = [TranscriptSegment(0, 12_400, 18_700, "A short explanation.")]
    assert fixed_window_chunks(segments, 60_000, 15_000) == [
        ChunkDraft(0, 12_400, 18_700, "A short explanation.")
    ]


def test_overlapping_windows_and_final_partial_window():
    segments = [TranscriptSegment(i, i * 15_000, (i + 1) * 15_000, str(i)) for i in range(8)]
    result = fixed_window_chunks(segments, 60_000, 15_000)
    assert result == [
        ChunkDraft(0, 0, 60_000, "0 1 2 3"),
        ChunkDraft(1, 45_000, 105_000, "3 4 5 6"),
        ChunkDraft(2, 90_000, 120_000, "6 7"),
    ]
    assert fixed_window_chunks(segments, 60_000, 15_000) == result


def test_crossing_segment_is_kept_whole_with_truthful_timestamps():
    segments = [
        TranscriptSegment(0, 0, 55_000, "Introduction."),
        TranscriptSegment(1, 55_000, 75_000, "Complete explanation."),
        TranscriptSegment(2, 75_000, 120_000, "Conclusion."),
    ]
    assert fixed_window_chunks(segments, 60_000, 0) == [
        ChunkDraft(0, 0, 75_000, "Introduction. Complete explanation."),
        ChunkDraft(1, 55_000, 120_000, "Complete explanation. Conclusion."),
    ]


def test_half_open_boundaries_do_not_duplicate_touching_segments():
    segments = [
        TranscriptSegment(0, 0, 60_000, "First."),
        TranscriptSegment(1, 60_000, 120_000, "Second."),
    ]
    assert fixed_window_chunks(segments, 60_000, 0) == [
        ChunkDraft(0, 0, 60_000, "First."),
        ChunkDraft(1, 60_000, 120_000, "Second."),
    ]


def test_silent_windows_are_skipped_with_contiguous_chunk_indexes():
    segments = [
        TranscriptSegment(0, 0, 10_000, "First."),
        TranscriptSegment(1, 180_000, 190_000, "Later."),
    ]
    assert fixed_window_chunks(segments, 60_000, 0) == [
        ChunkDraft(0, 0, 10_000, "First."),
        ChunkDraft(1, 180_000, 190_000, "Later."),
    ]


@pytest.mark.parametrize("window, overlap", [(0, 0), (-1, 0), (60, -1), (60, 60), (60, 61)])
def test_invalid_parameters(window, overlap):
    with pytest.raises(ValueError):
        fixed_window_chunks([], window, overlap)


@pytest.mark.parametrize(
    "segments",
    [
        [TranscriptSegment(0, -1, 10, "text")],
        [TranscriptSegment(0, 10, 10, "text")],
        [TranscriptSegment(-1, 0, 10, "text")],
        [TranscriptSegment(0, 0, 10, "  ")],
        [TranscriptSegment(1, 0, 10, "first"), TranscriptSegment(0, 10, 20, "second")],
        [TranscriptSegment(0, 10, 20, "first"), TranscriptSegment(1, 0, 10, "second")],
    ],
)
def test_invalid_segments(segments):
    with pytest.raises(ValueError):
        fixed_window_chunks(segments, 60_000, 15_000)


def test_overlapping_asr_segments_preserve_input_order_and_maximum_end():
    segments = [
        TranscriptSegment(0, 0, 100_000, "Long."),
        TranscriptSegment(1, 10_000, 20_000, "Nested."),
        TranscriptSegment(2, 70_000, 80_000, "Later."),
    ]
    assert fixed_window_chunks(segments, 60_000, 0) == [
        ChunkDraft(0, 0, 100_000, "Long. Nested."),
        ChunkDraft(1, 0, 100_000, "Long. Later."),
    ]
