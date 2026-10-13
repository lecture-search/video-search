# video-search
Semantic search over video recordings. Upload a lecture video and jump to the exact moment a concept is explained. Offline ingest pipeline (transcription, chunking, Qwen3 embeddings) + live query path with hybrid dense/BM25 retrieval and cross-encoder reranking. Evaluated on a hand-labeled set: recall@1, recall@5, p95 latency.
