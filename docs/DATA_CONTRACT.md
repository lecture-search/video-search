# Data Contract: Ingest ↔ Query (DRAFT v0)

The agreement between the **ingest pipeline** (Zach) and the **query path** (Chris).
The schema lives in `supabase/migrations/` (the first migration is `<timestamp>_initial_schema.sql`).
This doc covers the rules the schema can't enforce on its own.
Change either one by PR, with the other person reviewing. Every schema change is a **new** migration file;
never edit one that's already been pushed, and never change the hosted database through the dashboard.

## Schema at a glance

`auth_users` is Supabase's built-in `auth.users`. The two FKs on `transcript_segments` and `chunks`
(`video_id`, `user_id`) are one composite constraint on `videos(id, user_id)`.
Multi-column unique constraints aren't shown; see the migrations. Update this diagram in the same PR as any schema change.

```mermaid
erDiagram
  auth_users ||--o{ videos : uploads
  videos ||--o{ transcript_segments : "transcribed into"
  videos ||--o{ chunks : "split into"
  index_versions ||--o{ chunks : produces
  auth_users {
    uuid id PK
  }
  videos {
    uuid id PK
    uuid user_id FK
    text title
    text storage_path
    int duration_ms
    text external_ref "unique per user"
    video_status status
    text error
    timestamptz created_at
    timestamptz updated_at
  }
  transcript_segments {
    bigint id PK
    uuid video_id FK "with user_id"
    uuid user_id FK "with video_id"
    int seq "unique per video"
    int start_ms
    int end_ms
    text content
    text asr_model
  }
  chunks {
    bigint id PK
    uuid video_id FK "with user_id"
    uuid user_id FK "with video_id"
    smallint index_version_id FK
    int chunk_index
    int start_ms
    int end_ms
    text content
    vector_1024 embedding "HNSW index"
    tsvector tsv "generated, GIN index"
    timestamptz created_at
  }
  index_versions {
    smallint id PK
    text name UK
    text chunker
    jsonb chunker_params
    text embedding_model
    smallint embedding_dim
    bool is_active "only one true"
    timestamptz created_at
  }
```

## Who writes what

| Table | Written by | Read by |
|---|---|---|
| `videos` | Frontend (insert on upload), ingest (`status`, `duration_ms`, `error`) | Frontend, query |
| `transcript_segments` | Ingest | Ingest (re-chunking), frontend (transcript view) |
| `index_versions` | Whoever adds a chunking strategy (via PR) | Ingest, query |
| `chunks` | Ingest | Query (via `search_chunks()`) |

The ingest worker connects with the **service role** (bypasses RLS). The frontend connects as the
logged-in user, and RLS limits them to their own rows. End users can't write `chunks` or `transcript_segments`.

## Conventions both sides must follow

1. **Time** is integer milliseconds from the start of the video. A span is `[start_ms, end_ms)`.
2. **`chunks.content` is exactly the text that was embedded.** The same text feeds the keyword index
   (`tsv` is generated from it), so dense and lexical retrieval see identical text. Don't clean or
   rewrite text in one place but not the other.
3. **Embeddings:** `Qwen/Qwen3-Embedding-0.6B`, 1024 dims, L2-normalized.
   - Documents (chunks) are embedded **as-is, with no instruction prefix**.
   - Queries are embedded **with an instruction prefix**, e.g.
     `Instruct: Given a student's question, retrieve the lecture transcript passage that answers it\nQuery: {q}`
   - ⚠️ Verify the exact prompt format against the current Qwen3-Embedding model card before relying on it.
     Whatever we pick, it's a shared constant in code, not something each side retypes.
4. **Chunk ordering:** `chunk_index` is 0-based and contiguous per `(video_id, index_version_id)`.
   Overlapping spans are allowed (sliding windows); gaps should be rare and intentional.
5. **Index versions are immutable.** A new chunking strategy or embedding model means a new
   `index_versions` row, never edits to an old one. Exactly one version is `is_active`; that's what the
   app searches. Other versions stay around for ablations.

## Video status lifecycle

```
uploaded → transcribing → transcribed → indexing → ready
                 ↘              ↘           ↘
                              failed (with videos.error set)
```

- Ingest sets `ready` only after **all** chunks for the **active** index version are written,
  in one transaction where possible. The query side may assume `ready` means fully searchable.
- Re-indexing an already-ready video under a new (inactive) version doesn't change its status.

## Query side guarantees

- `search_chunks()` returns **up to `p_match_count` candidates** (default 50), fused with RRF from the dense
  and keyword branches. The cross-encoder rerank happens in Python on those candidates, and the UI shows the top few.
- Keep `p_match_count * 2 ≤ 200`. The function pins `hnsw.ef_search = 200`; larger requests get silently capped.
- The lexical branch uses Postgres `ts_rank_cd`, **not true BM25**. If the ablation needs real BM25,
  we swap that branch out (ParadeDB `pg_search`, or BM25 in Python) and label the results accordingly.

## Evaluation set

Lives in the repo as `eval/queries.jsonl`, versioned with git and changed via PR. Eval videos are uploaded
under a dedicated eval account with `external_ref` set, so the eval set stays stable even if DB ids change.

```json
{"id": "q0001", "external_ref": "ocw-6.006-f11-lec01", "query": "where does he explain why we need asymptotic notation",
 "gold_start_ms": 412000, "gold_end_ms": 471000, "labeler": "chris", "type": "paraphrase", "notes": ""}
```

- **`type`**: `keyword` (shares words with the transcript) or `paraphrase` (little word overlap).
  We need both. Paraphrase queries are where dense retrieval should beat keyword search, and that gap is the story.
- **Hit rule:** a retrieved chunk is correct if its span overlaps `[gold_start_ms − 15s, gold_end_ms + 15s]`
  on the right video. Metrics: recall@1, recall@5, MRR, plus p50/p95 end-to-end query latency.
- **Labeling rules:**
  1. Write queries and label gold spans **before** looking at any system output, so the set isn't
     biased toward what the system already finds.
  2. Write queries the way a student would actually type them. Short and messy is fine.
  3. Label the span where the answer is actually given, not where the topic is first mentioned.
  4. Split videos between labelers, then have each person spot-check ~10% of the other's labels.
- **Freeze a test split.** Tune on a dev split and report final numbers on a held-out test split that
  nobody tunes against.

## Open questions to settle together

- [ ] ASR model and settings (Whisper variant, word-level timestamps or segment-level only?)
- [ ] First chunking strategy for v1 (e.g. 60s windows with 15s overlap?) and the second one to compare against
- [ ] Batch vs. per-upload ingest; how the worker picks up `uploaded` videos (polling vs. a queue)
- [ ] Max upload size and duration; what happens to the video file after transcription (keep or delete?)
- [ ] Hosting: Supabase project ownership and who holds the service-role key
- [ ] Where embedding inference runs for queries (same box as the API? GPU or CPU?), since it dominates latency
