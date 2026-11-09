# Local transcription

Install the optional ASR dependency:

```bash
uv sync --extra dev --extra transcription
```

Run from the repository root with a local recording:

```bash
uv run python -m video_search.ingest.transcribe data/lecture.mp4 --model small --language en
```

`small` is an example for a first smoke test, not a selected research baseline.
The first run downloads model weights. Subsequent runs can reuse the cached model.
The default device is CPU with int8 computation; CUDA users can explicitly choose
`--device cuda --compute-type float16`. PyAV decodes audio/video without a separate
system FFmpeg installation. This adapter does not use Apple's MPS backend.

The command emits JSON to stdout with segments, language, duration, and the ASR
configuration. Keep saved media and transcript output in gitignored `data/`.
Times use integer milliseconds and half-open spans. Starts round down and ends
round up. Text is preserved, blank segments are omitted, and sequences are
assigned contiguously. Silence returns an empty segment list. Errors exit nonzero.

Programmatic use, including the chunking handoff:

```python
from video_search.ingest.chunk import fixed_window_chunks
from video_search.ingest.transcribe import FasterWhisperTranscriber, TranscriptionConfig

transcriber = FasterWhisperTranscriber(TranscriptionConfig(model="small", language="en"))
transcript = transcriber.transcribe("data/lecture.mp4")
chunks = fixed_window_chunks(transcript.segments, window_ms=60_000, overlap_ms=15_000)
```

Reuse the transcriber across recordings to avoid loading the model repeatedly.
Freeze the model, language, VAD and decoding settings and persist the transcript
before comparing chunkers. This PR supplies segment timestamps, not word alignment,
and does not yet write Supabase rows or manage upload/job status.
