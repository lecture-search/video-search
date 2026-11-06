# Labeling guidelines

Each line of `queries.jsonl` is one query:

```json
{"id": "q0001", "external_ref": "ocw-6.006-f11-lec01", "query": "where does he explain why we need asymptotic notation", "gold_start_ms": 412000, "gold_end_ms": 471000, "labeler": "chris", "type": "paraphrase", "notes": ""}
```

- `external_ref` matches `videos.external_ref`. Labels use it instead of the database ID so they stay valid if the eval videos are re-uploaded.
- `gold_start_ms`/`gold_end_ms` bound the span that answers the query, in integer milliseconds from the start of the video.
- `labeler` is `chris` or `zach`.
- `type` is `keyword` (shares words with the transcript) or `paraphrase` (little word overlap). We need both. Paraphrase queries are where dense retrieval should beat keyword search, and that gap is the story.

## Rules

1. Write queries before looking at the transcript.
2. Write queries and label gold spans **before** looking at any system output, so the set isn't biased toward what the system already finds.
3. Write queries the way a student would actually type them. Short and messy is fine.
4. Label the span where the answer is actually given, not where the topic is first mentioned.
5. Split videos between labelers, then have each person spot-check ~10% of the other's labels.

(Add rules here as you hit ambiguous cases.)
