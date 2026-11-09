# Labeling guidelines

Each line of `queries.jsonl` is one query:

```json
{"id": "q0001", "query": "where does he explain why we need asymptotic notation", "gold_spans": [{"external_ref": "ocw-6.006-f11-lec01", "start_ms": 412000, "end_ms": 471000}], "labeler": "chris", "type": "paraphrase", "notes": ""}
```

- `gold_spans` lists every place that answers the query, in any order. Most queries have one span. A query gets more only when the lecture gives the answer again somewhere else (rules 5 and 6).
- Each span names its video by `external_ref`, which matches `videos.external_ref`. Labels use it instead of the database ID so they stay valid if the eval videos are re-uploaded. The format allows a query's spans to be in different videos, but see rule 6 for what to label for now.
- `start_ms`/`end_ms` bound one span that answers the query, `[start_ms, end_ms)`, in integer milliseconds from the start of the video.
- `labeler` is `chris` or `zach`.
- `type` is `keyword` (shares words with the transcript) or `paraphrase` (little word overlap). We need both. Paraphrase queries are where dense retrieval should beat keyword search, and that gap is the story.

## Rules

1. Write queries before looking at the transcript.
2. Write queries and label gold spans **before** looking at any system output, so the set isn't biased toward what the system already finds.
3. Write queries the way a student would actually type them. Short and messy is fine.
4. Label the span where the answer is actually given, not where the topic is first mentioned. Take the most care with `start_ms`: the eval scores a result by where it starts playback relative to `start_ms`.
5. A span must stand on its own: someone who jumps to its start gets the answer without having watched any other span. A passing mention or a reference back ("as we saw with big-O earlier") is not a span. Extra spans make a hit easier, so when in doubt, leave it out.
6. List every span that qualifies under rule 5 in the video you're labeling. A qualifying span left out turns a correct result into a miss. For now, don't search other videos for spans. Whether queries also get spans from other lectures depends on whether the eval searches one lecture or the whole corpus, which isn't decided yet.
7. Split videos between labelers, then have each person spot-check ~10% of the other's labels. Check both the span boundaries and whether any qualifying span is missing.

(Add rules here as you hit ambiguous cases.)
