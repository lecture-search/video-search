# Saved-transcript chunking (November 27 / December 11 milestones)

Reuse the JSON emitted by the transcription CLI; these commands do not load an
ASR model or retranscribe the lecture. Run them from the repository root:

```bash
uv run python -m video_search.ingest.pipeline data/test-transcript.json --strategy fixed_window --window-ms 60000 --overlap-ms 15000 --output data/fixed-chunks.json
uv run python -m video_search.ingest.pipeline data/test-transcript.json --strategy sentence_aligned --target-words 150 --output data/sentence-chunks.json
```

Open the generated JSON to inspect each chunk's content, start/end milliseconds,
and contiguous zero-based index. Compare boundaries with the recording. Output
also contains the strategy/parameters, original ASR metadata and input SHA-256 so
experiments can verify they used the same transcript. Output paths must be new:
existing files, including the source transcript, are never overwritten. Omit
`--output` to print JSON. Save generated data only under gitignored `data/`.

## Fixed window

The existing baseline selects whole ASR segments overlapping each window. Windows
are anchored at zero and advance by window minus overlap. Chunk spans cover their
actual text, so they can extend beyond nominal windows. Empty windows are skipped.

## Sentence aligned

Accumulate ASR segments until a segment ends in `.`, `!` or `?` (optionally followed
by closing quotes/brackets). Common abbreviations such as `Dr.` do not close a
sentence. Greedily group these sentences up to a configurable **whitespace word**
target. This is not an embedding-token budget. A sentence larger than the target
stays whole; the last unfinished sentence is retained. This version adds no overlap.

All text within an ASR segment stays together, including multiple sentences in
one segment, because exact intra-segment timing is unavailable. An unpunctuated
transcript can produce one very large chunk. The heuristic can misidentify uncommon
abbreviations or incorrect ASR punctuation; it is not a linguistic sentence parser.
Spans always cover all included ASR segments and text retains the original segment
content joined by spaces. Sentence-aligned input is not yet word-aligned input.

The example sizes are trial settings, not selected experimental winners. Neither
command generates embeddings, writes Supabase rows, or evaluates retrieval quality.
Semantic chunking is a later milestone.

## Local validation (2026-12-10)

Ran both commands on the existing 896-segment lecture transcript (duration to the
last speech segment: 2,577 seconds). Fixed 60s/15s windows produced 57 chunks;
sentence alignment at a 150-word target produced 47 chunks. Both covered every
source segment; the sentence output preserved the complete text in order, with
no duplication. Both outputs have the same source fingerprint. These are local
integration checks, not evidence of better retrieval or manual video alignment.
Generated files are `data/dec10-fixed-chunks.json` and
`data/dec10-sentence-chunks.json` and remain gitignored.
