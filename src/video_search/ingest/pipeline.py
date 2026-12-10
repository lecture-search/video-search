"""Local saved-transcript -> chunk JSON stage. No ASR, embeddings, or DB writes."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from video_search.ingest.chunk import (
    TranscriptSegment,
    fixed_window_chunks,
    sentence_aligned_chunks,
    validate_segments,
)


def load_transcript(path: str | Path) -> tuple[list[TranscriptSegment], dict[str, Any], str]:
    """Load transcription CLI JSON, preserving metadata and fingerprinting input.

    Returns validated segments, metadata excluding segments, and a SHA-256 of the
    original file bytes. Does not import or run any transcription model.
    """
    raw = Path(path).read_bytes()
    document = json.loads(raw)
    if not isinstance(document, dict) or not isinstance(document.get("segments"), list):
        raise ValueError("transcript must be an object containing a segments list")
    segments = []
    for index, row in enumerate(document["segments"]):
        if not isinstance(row, dict):
            raise ValueError(f"segment {index} must be an object")
        try:
            segments.append(
                TranscriptSegment(
                    sequence=row["sequence"],
                    start_ms=row["start_ms"],
                    end_ms=row["end_ms"],
                    content=row["content"],
                )
            )
        except KeyError as exc:
            raise ValueError(f"segment {index} missing field: {exc.args[0]}") from exc
    validate_segments(segments)
    metadata = {key: value for key, value in document.items() if key != "segments"}
    return segments, metadata, hashlib.sha256(raw).hexdigest()


def chunk_saved_transcript(
    path: str | Path,
    *,
    strategy: str,
    window_ms: int | None = None,
    overlap_ms: int | None = None,
    target_words: int | None = None,
) -> dict[str, Any]:
    """Run an explicitly configured chunker and return reproducible local output."""
    segments, metadata, digest = load_transcript(path)
    params: dict[str, int]
    if strategy == "fixed_window":
        if window_ms is None or overlap_ms is None or target_words is not None:
            raise ValueError("fixed_window requires window_ms and overlap_ms only")
        chunks = fixed_window_chunks(segments, window_ms, overlap_ms)
        params = {"window_ms": window_ms, "overlap_ms": overlap_ms}
    elif strategy == "sentence_aligned":
        if target_words is None or window_ms is not None or overlap_ms is not None:
            raise ValueError("sentence_aligned requires target_words only")
        chunks = sentence_aligned_chunks(segments, target_words)
        params = {"target_words": target_words}
    else:
        raise ValueError(f"unknown chunking strategy: {strategy}")
    return {
        "source_sha256": digest,
        "transcript_metadata": metadata,
        "chunker": strategy,
        "chunker_params": params,
        "chunks": [asdict(chunk) for chunk in chunks],
    }


def main() -> None:
    """Run a saved transcript through either strategy; output JSON or a new file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transcript", type=Path)
    parser.add_argument("--strategy", required=True, choices=["fixed_window", "sentence_aligned"])
    parser.add_argument("--window-ms", type=int)
    parser.add_argument("--overlap-ms", type=int)
    parser.add_argument("--target-words", type=int)
    parser.add_argument(
        "--output", type=Path, help="Create a new file; existing files are not overwritten"
    )
    args = parser.parse_args()
    try:
        result = chunk_saved_transcript(
            args.transcript,
            strategy=args.strategy,
            window_ms=args.window_ms,
            overlap_ms=args.overlap_ms,
            target_words=args.target_words,
        )
        text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        if args.output:
            with args.output.open("x", encoding="utf-8") as output:
                output.write(text)
        else:
            print(text, end="")
    except (ValueError, OSError, UnicodeError) as exc:
        parser.exit(1, f"Chunking failed: {exc}\n")


if __name__ == "__main__":
    main()
