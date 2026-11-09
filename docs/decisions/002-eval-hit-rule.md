# 002: Eval hit rule

**Date:** 2026-11-08  **Author:** Chris Benjamin

## Context

The eval reports recall@1, recall@5 and MRR. Each labeled query in `eval/data/queries.jsonl` has one or more gold spans. Each span is a range `[start_ms, end_ms)` in one video where the answer is actually given. The system doesn't return spans of its own choosing. It returns chunks, and clicking a result jumps the player to the chunk's `start_ms`. So the metrics need a rule for when a returned chunk counts as answering the query.

`docs/DATA_CONTRACT.md` already stated a hit rule, written with the initial schema before any eval code existed: a chunk is correct if it overlaps `[gold_start_ms − 15s, gold_end_ms + 15s]` on the right video. This ADR revisits that rule now that the metrics are being implemented.

Three things constrained the rule:

- **It should measure what the user experiences.** The product promise is "jump to the exact timestamp." What matters is where playback starts.
- **It must not favor a chunk size for reasons unrelated to that experience.** Chunking is still undecided, and the eval will be used to compare chunking strategies.
- **It must be fixed before any labels or results exist.** Choosing it after seeing numbers would amount to tuning on the eval set. When this was decided, `queries.jsonl` was empty and no part of the search pipeline ran.

## Options considered

The examples below use the gold span from `LABELING.md`, 6:52 to 7:51 (59 s).

**Any overlap, with or without padding.** A chunk is a hit if it overlaps the gold span at all. The original rule in `DATA_CONTRACT.md` was this option with 15 s of padding on each side. It's simple, but it rewards long chunks. A 0:00–10:00 chunk contains the whole answer and counts as a hit, even though it drops the user at the start of the lecture. Chunking comparisons would favor larger chunks automatically. Padding makes this slightly worse: a chunk that ends up to 15 s before the answer begins also counts.

**Temporal IoU threshold.** A chunk is a hit if the intersection of the two spans divided by their union is at least some threshold, typically 0.5. This is the usual scoring in video moment retrieval benchmarks such as Charades-STA and QVHighlights. It fixes the long-chunk problem, but it fits this system poorly:

- It scores the chunk's end, which the user never sees.
- Those benchmarks score systems that predict arbitrary start and end times. Here the chunker fixes the boundaries before search runs, so IoU mostly measures whether chunk length happens to match the length of each gold span. A chunk that sits entirely inside a gold span fails IoU ≥ 0.5 whenever the span is more than twice as long as the chunk. With 30 s chunks, every gold span over 60 s is unreachable, even for a chunk that starts exactly where the answer starts.

**Start window (chosen).** A chunk is a hit if its start falls within a window around the gold start. This scores only where the user lands, and on its own it doesn't depend on chunk length.

## Decision

A returned chunk is a hit when it hits any of the query's gold spans. It hits a span when all of these hold:

1. It comes from the span's video.
2. `span.start_ms - 30_000 <= chunk.start_ms <= span.start_ms + 10_000`, inclusive at both ends.
3. `chunk.start_ms < span.end_ms`.

The chunk's end is ignored.

- **The window is asymmetric.** Landing up to 30 s early costs the user some lead-in before the answer. Landing late skips the beginning of the answer, so the tolerance is tighter: 10 s means missing at most a sentence or two.
- **The end cap (rule 3)** matters only for answers shorter than 10 s. Without it, a chunk starting after a 5 s answer has ended could still count, because it falls inside the 10 s late tolerance.
- **A query can have several gold spans.** Lecturers often return to a topic, and a second explanation answers the query as well as the first. With only one span per query, a result that found the other explanation would count as a miss. A result needs to hit only one span, since the user needs one good place to land. To keep this from making hits too easy, a span counts only if it answers the query on its own. Passing mentions and references back to earlier material don't count (rules 5 and 6 in `LABELING.md`).
- **Spans can be in different videos.** Each span names its own video, so the format supports queries answered in more than one lecture. For now, labelers record spans only in the video they're labeling. Whether to look in other lectures depends on whether the eval searches one lecture or the whole corpus, which isn't decided.
- **The metrics.** For each query, find the rank of the first result that hits any of its spans, in the result list as it would be shown to the user. Recall@k is the fraction of queries whose first hit is in the top k. MRR is the mean of 1/rank, with 0 for a query that has no hit.
- **The values** (30 s, 10 s) were chosen on 2026-11-08, before any labels or results existed. They are a judgment about user experience, not a measured result.

This is implemented in `eval/metrics.py`. The rule is `is_hit`, the tolerance is `PRIMARY_TOLERANCE`, and `first_hit_rank` takes a query's list of spans.

Status: accepted on 2026-11-09. Chris proposed it on 2026-11-08 and Zach agreed. His agreement was needed for two reasons: it replaces the hit rule in the shared `DATA_CONTRACT.md`, and it determines how his chunking options will be scored (see Consequences). `DATA_CONTRACT.md` now states this rule and links here.

## Consequences

- **Recall has a ceiling that depends on chunking.** The window is 40 s wide. If chunk starts are farther apart than that, some gold starts have no chunk start in their window, and no retriever can score a hit on them. Assuming gold starts are spread evenly relative to chunk starts, the best possible recall for a single-span query is about `min(1, 40 s / stride)`, where stride is the distance between consecutive chunk starts. Queries with several spans have more chances to be reachable. Very short answers lower the ceiling slightly, because the end cap narrows their window.

  | Stride | Best possible recall (one span) |
  |---|---|
  | 30 s | 100% |
  | 45 s | ~89% |
  | 60 s | ~67% |
  | 120 s | ~33% |

  A 45 s stride is what the contract's candidate v1 chunking, 60 s windows with 15 s overlap, would give. What matters is the stride, not the chunk length, so long chunks that overlap (for example 90 s chunks starting every 20 s) still reach 100%. This is intended: a 60 s stride really can drop the user up to a minute from the answer. But it means a low score could come from chunking rather than retrieval. Chunking comparisons should report **oracle recall** next to recall@k. Oracle recall is the fraction of queries for which at least one chunk in the index is a hit, regardless of ranking. It isn't implemented yet.
- **Span starts carry most of the weight.** The rule uses `end_ms` only for the cap, so labelers should be most careful about where the answer actually begins (rule 4 in `LABELING.md`).
- **Labels must be complete.** A qualifying span that the labeler missed turns a correct result into a miss. The cross-check in `LABELING.md` (rule 7) now covers missing spans as well as boundaries.
- **Extra spans inflate recall if the span rule is applied loosely.** Every extra span is another way to score a hit, so labelers should leave out borderline spans.
- **Changing the values means a new eval setup.** Numbers computed under different tolerances aren't comparable. A change requires re-running every reported result and updating this ADR.
- **Deferred: temporal IoU as a diagnostic.** It may help compare how well chunk boundaries line up with gold spans. It will never be used to decide whether a search change is better.
- **Possible: a sensitivity check.** Reporting recall at other tolerances (for example 15/5 and 45/15) would show whether conclusions depend on the exact values. 30/10 stays the headline either way.
