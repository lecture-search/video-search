# 003: Sentence-aligned local chunking

**Date:** 2026-12-10 **Author:** Zach Ourfalian

## Context

The November 27 milestone requires reusing saved transcripts with the fixed-window
baseline. The December 11 milestone adds sentence-aligned chunking. Existing ASR
output has segment timestamps, not word timestamps.

## Options considered

- Split inside segments: finer linguistic boundaries, but exact timing is unavailable.
- Use every ASR segment as a sentence: easy, but ASR can split a sentence across segments.
- Accumulate whole segments until terminal punctuation: preserves timestamps and
  permits sentences spanning segments. Selected as the first deterministic baseline.

## Decision

Use punctuation at segment ends with a small abbreviation exclusion list. Pack the
resulting groups greedily using an explicit soft word target, with no overlap.
Preserve oversized sentences and trailing unpunctuated text. Keep the existing
fixed-window behavior and give both methods a saved-transcript CLI. Record input
hash, ASR metadata and chunker parameters alongside output for reproducibility.

## Consequences

No new model or dependency is required. Sentence detection depends on ASR punctuation;
multi-sentence segments remain atomic. Missing punctuation can yield oversized chunks.
The word target is not an embedding-token limit. Parameters remain experimental.
No claim of retrieval improvement is made: the labeled evaluation dataset is empty
and the evaluation runner is still a placeholder. These milestones verify grouping
and local integration; retrieval comparisons follow in later milestones.
