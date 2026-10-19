# Architecture

Two pipelines:
- **Ingest (offline):** upload -> transcribe -> chunk -> embed -> dense + BM25 indexes + manifest
- **Query (live):** query -> dense + BM25 retrieval -> fusion -> cross-encoder rerank -> Hits

`src/video_search/common/schema.py` is the contract between them.
