import json

import pytest

from video_search.ingest.chunk import ChunkDraft, TranscriptSegment, sentence_aligned_chunks
from video_search.ingest.pipeline import chunk_saved_transcript, load_transcript, main


def segments(*texts):
    return [
        TranscriptSegment(i, i * 10_000, (i + 1) * 10_000, text) for i, text in enumerate(texts)
    ]


def test_sentence_spans_segments_and_packs_complete_sentences():
    source = segments("A graph", "has edges.", "Search visits nodes.", "Final thought")
    assert sentence_aligned_chunks(source, 5) == [
        ChunkDraft(0, 0, 20_000, "A graph has edges."),
        ChunkDraft(1, 20_000, 40_000, "Search visits nodes. Final thought"),
    ]


def test_exact_budget_and_terminal_quotes():
    source = segments('He said "Hello!"', "Then left?", "Yes.")
    assert [c.content for c in sentence_aligned_chunks(source, 5)] == [
        'He said "Hello!" Then left?',
        "Yes.",
    ]


def test_abbreviation_does_not_end_sentence():
    source = segments("Ask Dr.", "Smith for help.", "Next.")
    assert [c.content for c in sentence_aligned_chunks(source, 1)] == [
        "Ask Dr. Smith for help.",
        "Next.",
    ]


def test_oversized_sentence_and_multi_sentence_segment_are_not_split():
    source = segments("One. Two. Three.", "An unfinished", "long thought")
    assert [c.content for c in sentence_aligned_chunks(source, 1)] == [
        "One. Two. Three.",
        "An unfinished long thought",
    ]


def test_empty_and_invalid_inputs():
    assert sentence_aligned_chunks([], 10) == []
    for target in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            sentence_aligned_chunks([], target)
    with pytest.raises(ValueError):
        sentence_aligned_chunks([TranscriptSegment(0, 5, 5, "Bad.")], 10)


def test_sentence_text_order_spans_and_determinism():
    source = [TranscriptSegment(0, 100, 50_000, "Long."), TranscriptSegment(1, 200, 300, "Nested.")]
    result = sentence_aligned_chunks(source, 10)
    assert result == [ChunkDraft(0, 100, 50_000, "Long. Nested.")]
    assert result == sentence_aligned_chunks(source, 10)


@pytest.fixture
def transcript_file(tmp_path):
    path = tmp_path / "transcript.json"
    path.write_text(
        json.dumps(
            {
                "segments": [
                    {
                        "sequence": i,
                        "start_ms": i * 30_000,
                        "end_ms": (i + 1) * 30_000,
                        "content": text,
                    }
                    for i, text in enumerate(["First explanation.", "Second explanation.", "Last."])
                ],
                "language": "en",
                "config": {"model": "small"},
                "duration_ms": 90_000,
            }
        ),
        encoding="utf-8",
    )
    return path


def test_saved_transcript_fixed_baseline_and_metadata(transcript_file):
    original = transcript_file.read_bytes()
    result = chunk_saved_transcript(
        transcript_file, strategy="fixed_window", window_ms=60_000, overlap_ms=15_000
    )
    assert result["chunks"] == [
        {
            "chunk_index": 0,
            "start_ms": 0,
            "end_ms": 60_000,
            "content": "First explanation. Second explanation.",
        },
        {
            "chunk_index": 1,
            "start_ms": 30_000,
            "end_ms": 90_000,
            "content": "Second explanation. Last.",
        },
    ]
    assert result["transcript_metadata"]["config"]["model"] == "small"
    assert len(result["source_sha256"]) == 64
    assert transcript_file.read_bytes() == original
    assert result == chunk_saved_transcript(
        transcript_file, strategy="fixed_window", window_ms=60_000, overlap_ms=15_000
    )


def test_same_source_can_be_rechunked(transcript_file):
    fixed = chunk_saved_transcript(
        transcript_file, strategy="fixed_window", window_ms=60_000, overlap_ms=0
    )
    sentence = chunk_saved_transcript(transcript_file, strategy="sentence_aligned", target_words=2)
    assert fixed["source_sha256"] == sentence["source_sha256"]
    assert len(sentence["chunks"]) == 3
    assert sentence["chunker_params"] == {"target_words": 2}


@pytest.mark.parametrize(
    "document",
    [
        [],
        {},
        {"segments": {}},
        {"segments": [None]},
        {"segments": [{}]},
        {"segments": [{"sequence": 0, "start_ms": "0", "end_ms": 5, "content": "Text."}]},
        {"segments": [{"sequence": 0, "start_ms": 0, "end_ms": 5, "content": None}]},
    ],
)
def test_rejects_malformed_json_schema(tmp_path, document):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError):
        load_transcript(path)


@pytest.mark.parametrize(
    "settings",
    [
        {"strategy": "unknown"},
        {"strategy": "fixed_window"},
        {"strategy": "sentence_aligned"},
        {"strategy": "sentence_aligned", "target_words": 5, "window_ms": 1000},
    ],
)
def test_invalid_strategy_configuration(transcript_file, settings):
    with pytest.raises(ValueError):
        chunk_saved_transcript(transcript_file, **settings)


def test_cli_output_and_overwrite_protection(transcript_file, tmp_path, monkeypatch, capsys):
    path = tmp_path / "chunks.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "pipeline",
            str(transcript_file),
            "--strategy",
            "sentence_aligned",
            "--target-words",
            "2",
            "--output",
            str(path),
        ],
    )
    main()
    assert len(json.loads(path.read_text())["chunks"]) == 3
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 1
    assert "Chunking failed" in capsys.readouterr().err
    assert len(json.loads(path.read_text())["chunks"]) == 3


def test_cli_stdout_and_invalid_file(tmp_path, transcript_file, monkeypatch, capsys):
    monkeypatch.setattr(
        "sys.argv",
        [
            "pipeline",
            str(transcript_file),
            "--strategy",
            "fixed_window",
            "--window-ms",
            "60000",
            "--overlap-ms",
            "0",
        ],
    )
    main()
    assert json.loads(capsys.readouterr().out)["chunker"] == "fixed_window"
    path = tmp_path / "invalid.json"
    path.write_text("not json")
    monkeypatch.setattr(
        "sys.argv", ["pipeline", str(path), "--strategy", "sentence_aligned", "--target-words", "2"]
    )
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 1
    assert not capsys.readouterr().out
