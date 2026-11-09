"""Local faster-whisper transcription into the ingest chunker's segment format.

Run ``python -m video_search.ingest.transcribe --help`` for the local JSON CLI.
The optional transcription dependency and model are loaded only when needed.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from video_search.ingest.chunk import TranscriptSegment


class TranscriptionError(RuntimeError):
    """Model loading, media decoding, inference, or segment validation failed."""


@dataclass(frozen=True)
class TranscriptionConfig:
    """Explicit model choice; CPU int8 works without a CUDA installation."""

    model: str
    language: str | None = None
    device: str = "cpu"
    compute_type: str = "int8"
    beam_size: int = 5
    vad_filter: bool = False

    def __post_init__(self) -> None:
        if not self.model.strip():
            raise ValueError("model must be a model name or a local model directory")
        if type(self.beam_size) is not int or self.beam_size <= 0:
            raise ValueError("beam_size must be a positive integer")
        if self.language is not None and not self.language.strip():
            raise ValueError("language must be a language code or None for auto-detection")


@dataclass(frozen=True)
class Transcript:
    """Transcript and ASR settings; retain these when comparing chunkers."""

    segments: tuple[TranscriptSegment, ...]
    config: TranscriptionConfig
    language: str
    duration_ms: int


class FasterWhisperTranscriber:
    """Load one reusable model and consume its lazy results before returning.

    PyAV decodes local audio/video directly; a separate audio extraction command
    is unnecessary. The first model load may download weights. Blank segments
    are skipped. Speech spans round outward to milliseconds so sub-millisecond
    segments remain valid. No speech produces an empty transcript.
    """

    def __init__(self, config: TranscriptionConfig) -> None:
        self.config = config
        self._model: Any = None

    def transcribe(self, media_path: str | Path) -> Transcript:
        path = Path(media_path)
        if not path.is_file():
            raise FileNotFoundError(f"Recording is not a local file: {path}")

        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:
                raise TranscriptionError(
                    "Install transcription dependencies: uv sync --extra dev --extra transcription"
                ) from exc
            try:
                self._model = WhisperModel(
                    self.config.model,
                    device=self.config.device,
                    compute_type=self.config.compute_type,
                )
            except Exception as exc:
                raise TranscriptionError("Failed to load the transcription model") from exc

        try:
            raw_segments, info = self._model.transcribe(
                str(path),
                language=self.config.language,
                beam_size=self.config.beam_size,
                vad_filter=self.config.vad_filter,
                word_timestamps=False,
                task="transcribe",
            )
            segments: list[TranscriptSegment] = []
            previous_start = -1.0
            for raw in raw_segments:
                if not raw.text.strip():
                    continue
                start, end = float(raw.start), float(raw.end)
                if (
                    not math.isfinite(start)
                    or not math.isfinite(end)
                    or start < 0
                    or end <= start
                    or start < previous_start
                ):
                    raise ValueError("ASR returned invalid or unordered segment timestamps")
                segments.append(
                    TranscriptSegment(
                        sequence=len(segments),
                        start_ms=math.floor(start * 1000),
                        end_ms=math.ceil(end * 1000),
                        content=raw.text,
                    )
                )
                previous_start = start
            duration = float(info.duration)
            if not math.isfinite(duration) or duration < 0:
                raise ValueError("ASR returned an invalid recording duration")
            return Transcript(
                segments=tuple(segments),
                config=self.config,
                language=info.language,
                duration_ms=math.ceil(duration * 1000),
            )
        except Exception as exc:
            # Inference runs during iteration, so this also catches lazy failures.
            raise TranscriptionError(f"Failed to transcribe {path.name}") from exc


def main() -> None:
    """Write one transcript JSON document to stdout; errors go to stderr."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("media", type=Path)
    parser.add_argument("--model", required=True, help="Model size/name or local model directory")
    parser.add_argument("--language", default=None, help="Language code; default auto-detects")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--compute-type", default="int8")
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--vad-filter", action="store_true")
    args = parser.parse_args()
    try:
        config = TranscriptionConfig(
            model=args.model,
            language=args.language,
            device=args.device,
            compute_type=args.compute_type,
            beam_size=args.beam_size,
            vad_filter=args.vad_filter,
        )
        transcript = FasterWhisperTranscriber(config).transcribe(args.media)
    except (ValueError, OSError, TranscriptionError) as exc:
        parser.exit(1, f"Transcription failed: {exc}\n")
    print(json.dumps(asdict(transcript), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
