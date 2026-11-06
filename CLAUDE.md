# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What this project is

**video-search** is a semantic search tool over lecture recordings. A user uploads their own lecture video, it gets transcribed and indexed, and they can then search it in plain language and jump to the exact timestamp.

- Repo: `lecture-search/video-search` on GitHub, MIT licensed.
- Two-person team: Chris Benjamin (@Christopher-Benjamin) and Zach Ourfalian (@ourfalianZach).
- It is also a two-semester honors thesis (applied/capstone track) for each of us, graduating spring 2027. Each of us writes a separate paper that must clearly separate our individual contributions. That's why ownership boundaries below matter.
- It's meant to be a portfolio project. Favor production-quality code, real measurements, and documented decisions over quick hacks.

## Current status

As of late October 2026 the repo is a skeleton: the directory structure, CI, tooling, Supabase schema, and stub files exist, but no pipeline, query, API, or frontend logic has been implemented yet. Treat existing `.py` and `.tsx` files as placeholders, not as working code to preserve. The Python dependencies in `pyproject.toml` are minimal (FastAPI, uvicorn, PyYAML); ML and database libraries still need to be added.

## Architecture

Two pipelines plus a web layer, sharing one data contract.

- **Ingest (offline):** transcribe → chunk → embed → index. Lives in `src/video_search/ingest/`.
- **Query (live):** hybrid retrieval (dense + lexical) → fusion (reciprocal rank fusion) → cross-encoder rerank. Retrieval and fusion run in SQL inside `search_chunks()`; the Python side in `src/video_search/query/` calls that function and reranks the candidates.
- **API:** FastAPI app in `src/video_search/api/`. `main.py` defines `app` and currently only has a `GET /health` endpoint. `routes_search.py`, `routes_upload.py`, and `jobs.py` (ingest job status for upload progress) exist but are not yet registered on the app; wire them in with `app.include_router(...)` when implementing them.
- **Web:** React + TypeScript + Vite in `web/`. `web/src/api/client.ts` is meant to be generated from FastAPI's OpenAPI spec.
- **Shared contract:** `src/video_search/common/` holds `schema.py` (`Chunk`, `Hit`, `IndexManifest`), `embeddings.py` (the single Qwen3 embedding wrapper used by both pipelines), and `config.py`.
- **Database:** Supabase (Postgres + pgvector). Schema lives in `supabase/migrations/`. Core tables: `videos`, `transcript_segments`, `chunks`, `index_versions`. A `search_chunks()` SQL function does hybrid search: it takes the query text and a 1024-dim query embedding, ranks chunks by dense similarity and by lexical match, and fuses the two lists with weighted reciprocal rank fusion (defaults: 50 candidates, `rrf_k` 60, equal dense/lexical weights). It can be scoped to an index version (default: the active one), a user, or a list of video IDs. The query path should call this function rather than reimplementing retrieval in Python.

Details that matter:
- **Dense side:** cosine distance over an HNSW index on `chunks.embedding`.
- **Lexical side is Postgres full-text search, not BM25.** It uses `websearch_to_tsquery('english', ...)` against the `chunks.tsv` column (GIN index), ranked with `ts_rank_cd`. Don't describe it as BM25 in code, docs, or results. If true BM25 is ever needed (e.g., for an ablation), it would mean an extension such as ParadeDB `pg_search` or computing BM25 in Python, and that is a decision to raise, not make silently.
- **It returns candidates, not final results.** The cross-encoder rerank happens in Python (`query/rerank.py`), e.g. 50 candidates → rerank → top 5 shown.
- **It runs as `SECURITY INVOKER`**, so for end users RLS restricts results to their own chunks. The eval harness connects with the service role and passes `p_user_id` to scope to the eval corpus.
- **It pins its own HNSW settings.** The function definition sets `hnsw.ef_search = 200` and `hnsw.iterative_scan = relaxed_order` (pgvector ≥ 0.8), so callers don't need to set anything on the session. Keep `p_match_count * 2 ≤ 200`; larger requests get silently capped.

The embedding dimension is fixed at 1024 by the schema (`extensions.vector(1024)`). Changing the embedding model or its output dimension requires a new migration and a full re-index under a new `index_versions` row. Row-level security isolates each user's data. `docs/DATA_CONTRACT.md` documents the schema, conventions, ownership, and open questions, with an ERD.

Other files worth knowing:
- `configs/default.yaml`: runtime settings, loaded by `common/config.py`.
- `supabase/migrations/20261021223401_initial_schema.sql`: the initial schema, including `search_chunks()`.
- `tests/test_schema.py`: contract tests for `common/schema.py`. `tests/ingest/` and `tests/query/` are empty so far; put new tests there.
- `web/src/pages/SearchPage.tsx` composes the components in `web/src/components/`.

Embeddings must come from the same model and wrapper at ingest time and query time. Never embed with a different model or normalization on one side only. The one intended difference is the instruction prefix: queries get one and documents are embedded as-is (see `docs/DATA_CONTRACT.md`). The prefix is a shared constant in the wrapper, not something each side retypes.

## Ownership

| Area | Owner |
|---|---|
| `src/video_search/ingest/` | Zach |
| `src/video_search/query/` | Chris |
| `src/video_search/api/` | Chris |
| `eval/` | Chris |
| `web/` | Both |
| `src/video_search/common/`, `supabase/migrations/`, `docs/DATA_CONTRACT.md` | Shared, both must agree |

Rules for Claude:
- Stay inside the area the current task is about. If a fix requires touching the other person's area, stop and say so instead of editing it.
- Changes to `common/schema.py`, migrations, or `docs/DATA_CONTRACT.md` break the other pipeline silently. Call these out explicitly in your summary and the PR description.
- Never edit an existing migration that has been merged. Create a new one with `supabase migration new <name>`.

## Commands

Python (uses `uv`, Python ≥ 3.11):

```bash
uv sync --extra dev          # install deps
uv run ruff check .          # lint
uv run ruff format .         # format
uv run mypy src              # type-check
uv run pytest                # tests (tests/ingest, tests/query, tests/fixtures)
uv run uvicorn video_search.api.main:app --reload   # run API locally
```

Frontend (from `web/`):

```bash
npm ci
npm run dev       # Vite dev server; proxies /api/* to FastAPI on localhost:8000 (strips the /api prefix)
npm run lint      # currently just `tsc --noEmit` (type-check); there is no ESLint setup
npm run build     # tsc --noEmit && vite build
npm run gen:api   # regenerate src/api/schema.d.ts from the running API's /openapi.json
```

Run `gen:api` (with the API running) whenever API request/response models change, so the frontend types stay in sync.

Local Supabase (Docker required):

```bash
supabase start      # start local stack, prints keys
supabase status     # show URLs/keys again
supabase stop
supabase migration new <name>
```

Do **not** run `supabase init` or `supabase link`. The config is already in the repo.

Before declaring a task done, run the Python checks (ruff, mypy, pytest) and, if `web/` changed, `npm run lint && npm run build`. CI runs the same checks on every PR.

## Environment and secrets

- Copy `.env.example` to `.env` and fill in keys from `supabase status`. `.env` is gitignored, never commit it.
- `SUPABASE_SECRET_KEY` bypasses row-level security. It is for the ingest worker and eval harness only. Never use it in `web/` or anything shipped to a browser.
- If code needs a new environment variable, add it to `.env.example` in the same change.
- Vite only exposes variables prefixed with `VITE_`. There is no `web/.env.example` yet; when the frontend first needs config (e.g. `VITE_SUPABASE_URL`, `VITE_SUPABASE_PUBLISHABLE_KEY`), create one.

## Git workflow

- Never commit directly to `main`. Work on a branch and open a pull request.
- Pre-commit hooks run ruff (with `--fix`), ruff-format, large-file check (1 MB), end-of-file and trailing-whitespace fixers. If a hook modifies files, re-stage and commit again; don't bypass with `--no-verify`.
- Keep PRs focused on one change. Write clear commit messages, since commit history is part of the portfolio.

## Data rules

- Users upload their own lectures. The app does not pull or scrape school lecture recordings (consent and IP reasons). Don't add features that do.
- Never commit videos, audio, transcripts, or built indexes. They live in `data/`, which is gitignored.
- Development and evaluation use public lectures (e.g., MIT OpenCourseWare).

## Evaluation

Quantitative claims depend on the eval set, so treat it carefully.

- `eval/data/queries.jsonl`: hand-labeled queries with gold timestamp spans. Labeling rules are in `eval/data/LABELING.md`. The record format isn't settled yet (see open questions).
- `eval/metrics.py` computes recall@1, recall@5, and MRR. `eval/run_eval.py` runs the harness. p95 query latency is also a tracked metric, but there is no benchmark script yet; ask before deciding where it goes.
- Do not generate, edit, or "fix" gold labels unless explicitly asked. Never tune parameters on the eval set and report the same set's numbers without flagging it.
- When a change could affect retrieval quality (chunking, embeddings, fusion, reranking), run the eval and report before/after numbers.

## Decisions and documentation

- `docs/architecture.md`: how the pieces fit together.
- `docs/decisions/`: short architecture decision records. Copy `000-template.md` and number sequentially (e.g., `001-chunking-strategy.md`). When a task involves a meaningful design choice (chunk size, fusion weights, reranker choice, index parameters), propose an ADR that records what was chosen, what was tried, and the eval numbers behind it. These feed directly into the thesis papers.

## Code style

- Ruff: line length 100, target py311, rules E, F, I, B, UP.
- Type hints on public functions; mypy must pass.
- Keep `notebooks/`-style exploration out of `src/`. Nothing in `src/` should import experimental code.

## Open questions / not yet decided

- Exact Qwen3 embedding model. `docs/DATA_CONTRACT.md` and the initial migration name `Qwen/Qwen3-Embedding-0.6B` as the working choice (its native output matches the schema's 1024 dims), but the contract is still a draft and `configs/default.yaml` says TBD.
- The cross-encoder reranker model and the transcription engine.
- The stub files `ingest/index_dense.py` and `ingest/index_bm25.py` predate the Supabase schema. Indexing now happens in Postgres (HNSW + GIN indexes built by the migration), so these are likely obsolete; the ingest step should just write rows to `chunks`. `query/fuse.py` is likely obsolete for the same reason, since fusion now happens in `search_chunks()`. Confirm with the team before deleting them.
- Stale BM25 wording should be updated to "full-text" in the README, `docs/architecture.md`, `configs/default.yaml` (`top_k_bm25`), and the stub docstrings. The README also references a `requirements.txt` that doesn't exist and an outdated folder layout.
- `common/schema.py` predates the Supabase schema and doesn't match it: `Chunk` uses float seconds and string IDs where the database uses integer milliseconds, bigint chunk IDs, and UUID video IDs, and `IndexManifest` overlaps with the `index_versions` table.
- The eval record format. `eval/data/LABELING.md` and `docs/DATA_CONTRACT.md` define different fields, and the contract gives a different path (`eval/queries.jsonl`).
- Chunking strategy (one of the two core hard problems, along with building the eval set).

If a task depends on one of these, ask rather than picking silently.
