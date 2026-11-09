# 002: Local transcription adapter

**Date:** 2026-11-09 **Author:** Zach Ourfalian

## Context

Chunking needs one reusable timestamped transcript per lecture. ASR must stay fixed
across the chunking experiments. Zach confirmed faster-whisper for implementation.

## Options considered

faster-whisper provides local Whisper inference and segment timestamps, and PyAV
handles media decoding. Hosted transcription and other local engines have not
been benchmarked for this project.

## Decision

Implement a faster-whisper adapter with an explicitly supplied model and configurable
language, device, precision, beam size and VAD. Initially use segment timestamps.
Keep the optional dependency separate from the core application and expose a local CLI.

## Consequences

The engine is selected, but the experimental model size/settings remain undecided.
CPU int8 is the execution default, not a measured quality/performance claim.
Model weights may be downloaded at first use. Whole-segment chunking can extend
beyond nominal time windows; exact word boundaries would need additional alignment.
No retrieval metrics or real-lecture ASR results are available yet.

Reference: https://github.com/SYSTRAN/faster-whisper
