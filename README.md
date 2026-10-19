# video-search

Semantic search over lecture recordings. Upload a lecture, search it in plain language, jump to the exact moment.

## Architecture

- **Ingest (offline):** transcribe → chunk → embed → dense + BM25 indexes
- **Query (live):** hybrid retrieval → fusion → cross-encoder rerank
- **Web:** React + TypeScript frontend over a FastAPI backend

See [docs/architecture.md](docs/architecture.md).

## Setup

```bash
# backend
uv sync --extra dev
uv run pre-commit install
uv run uvicorn video_search.api.main:app --reload

# frontend
cd web && npm install && npm run dev
```

## Evaluation

```bash
uv run python eval/run_eval.py
```

| Metric | Value |
|---|---|
| recall@1 | — |
| recall@5 | — |
| p95 latency | — |

## Team

- Chris Benjamin ([@Christopher-Benjamin](https://github.com/Christopher-Benjamin)): query path
- Zach Ourfalian ([@ourfalianZach](https://github.com/ourfalianZach)): ingest pipeline
- Frontend: shared
