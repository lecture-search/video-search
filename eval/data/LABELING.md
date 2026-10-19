# Labeling guidelines

Each line of `queries.jsonl`:

```json
{"query_id": "q001", "query": "...", "video_id": "...", "start_s": 0.0, "end_s": 0.0, "labeler": "chris|zach"}
```

- Write queries the way a student would actually search, before looking at the transcript.
- `start_s`/`end_s` bound the span that answers the query.
- (Add rules here as you hit ambiguous cases.)
