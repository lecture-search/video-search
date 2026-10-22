-- =============================================================================
-- lecture-search / video-search : database schema  (DRAFT v0)
-- Target: Postgres 15+ with pgvector >= 0.8 (e.g. Supabase)
--
-- Ownership:
--   Ingest pipeline (Zach) WRITES: videos.status, transcript_segments, chunks
--   Query path      (Chris) READS: chunks via search_chunks(); reranks in app code
--   Frontend        (both)  WRITES: videos (on upload), READS everything it owns
--
-- Conventions:
--   * All timestamps are INTEGER MILLISECONDS from start of video. Span = [start_ms, end_ms).
--   * Every user-owned row carries user_id (denormalized) so RLS and filters stay cheap.
--     A composite FK to videos(id, user_id) keeps it consistent.
--   * Embedding dimension is fixed at 1024 (Qwen3-Embedding-0.6B). Changing models
--     with a different dimension = a migration (new column or table).
-- =============================================================================

-- Supabase convention: extensions live in the "extensions" schema, not public.
-- vector types/opclasses below are schema-qualified so this file doesn't depend on search_path.
create schema if not exists extensions;
create extension if not exists vector with schema extensions;
-- gen_random_uuid() is built into Postgres 13+, no pgcrypto needed.

-- -----------------------------------------------------------------------------
-- index_versions: one row per (chunking strategy, embedding model) combination.
-- Lets several chunking strategies coexist for ablations without deleting data.
-- Never mutate chunker_params of an existing row; create a new version instead.
-- -----------------------------------------------------------------------------
create table index_versions (
  id               smallint generated always as identity primary key,
  name             text not null unique,      -- e.g. 'window60s-ov15s__qwen3-0.6b'
  chunker          text not null,             -- e.g. 'fixed_window', 'sentence_merge', 'topic_seg'
  chunker_params   jsonb not null default '{}'::jsonb,
  embedding_model  text not null,             -- e.g. 'Qwen/Qwen3-Embedding-0.6B'
  embedding_dim    smallint not null check (embedding_dim = 1024),
  is_active        boolean not null default false,  -- the version the app searches by default
  created_at       timestamptz not null default now()
);
-- At most one active version.
create unique index index_versions_one_active on index_versions (is_active) where is_active;

-- -----------------------------------------------------------------------------
-- videos: one row per uploaded lecture. The file itself lives in object storage.
-- -----------------------------------------------------------------------------
create type video_status as enum (
  'uploaded',      -- file in storage, nothing processed yet
  'transcribing',
  'transcribed',   -- transcript_segments written
  'indexing',      -- chunking + embedding in progress
  'ready',         -- chunks for the active index version exist; searchable
  'failed'         -- see videos.error
);

create table videos (
  id            uuid primary key default gen_random_uuid(),
  user_id       uuid not null references auth.users(id) on delete cascade,
  title         text not null,
  storage_path  text not null,           -- object-storage key; never store the file in the DB
  duration_ms   integer check (duration_ms > 0),
  external_ref  text,                    -- stable id for eval-corpus videos, e.g. 'ocw-6.006-f11-lec01'
  status        video_status not null default 'uploaded',
  error         text,
  created_at    timestamptz not null default now(),
  updated_at    timestamptz not null default now(),
  unique (id, user_id)                   -- target for composite FKs below
);
create index videos_user_recent on videos (user_id, created_at desc);
create unique index videos_user_external_ref on videos (user_id, external_ref)
  where external_ref is not null;

create or replace function touch_updated_at() returns trigger
language plpgsql
set search_path = ''
as $$
begin
  new.updated_at := now();
  return new;
end $$;

create trigger videos_touch before update on videos
  for each row execute function touch_updated_at();

-- -----------------------------------------------------------------------------
-- transcript_segments: raw ASR output, kept separately from chunks so we can
-- re-chunk (new index_version) without re-transcribing.
-- -----------------------------------------------------------------------------
create table transcript_segments (
  id         bigint generated always as identity primary key,
  video_id   uuid not null,
  user_id    uuid not null,
  seq        integer not null,                       -- 0-based order within the video
  start_ms   integer not null check (start_ms >= 0),
  end_ms     integer not null,
  content    text not null,
  asr_model  text not null,                          -- e.g. 'whisper-large-v3'
  check (end_ms > start_ms),
  unique (video_id, seq),
  foreign key (video_id, user_id) references videos (id, user_id) on delete cascade
);

-- -----------------------------------------------------------------------------
-- chunks: the unit of retrieval. Written by ingest, read by the query path.
-- -----------------------------------------------------------------------------
create table chunks (
  id                bigint generated always as identity primary key,
  video_id          uuid not null,
  user_id           uuid not null,
  index_version_id  smallint not null references index_versions (id) on delete cascade,
  chunk_index       integer not null,                -- 0-based order within (video, version)
  start_ms          integer not null check (start_ms >= 0),
  end_ms            integer not null,
  content           text not null,                   -- exactly the text that was embedded
  embedding         extensions.vector(1024) not null, -- L2-normalized
  tsv               tsvector generated always as (to_tsvector('english', content)) stored,
  created_at        timestamptz not null default now(),
  check (end_ms > start_ms),
  unique (video_id, index_version_id, chunk_index),
  foreign key (video_id, user_id) references videos (id, user_id) on delete cascade
);

-- Dense retrieval (cosine). HNSW on vector(1024) is within pgvector's 2000-dim index limit.
create index chunks_embedding_hnsw on chunks using hnsw (embedding extensions.vector_cosine_ops);
-- Lexical retrieval.
create index chunks_tsv_gin on chunks using gin (tsv);
-- Scoping filters.
create index chunks_user_version on chunks (user_id, index_version_id);
create index chunks_video_version on chunks (video_id, index_version_id, chunk_index);

-- -----------------------------------------------------------------------------
-- Row-level security.
-- End users (Supabase 'authenticated' role) only ever see their own rows.
-- The ingest worker connects with the service role, which bypasses RLS.
-- -----------------------------------------------------------------------------
alter table videos              enable row level security;
alter table transcript_segments enable row level security;
alter table chunks              enable row level security;
alter table index_versions      enable row level security;

create policy videos_owner on videos
  for all
  using      (user_id = (select auth.uid()))
  with check (user_id = (select auth.uid()));

-- Users read their own segments/chunks; only the ingest worker writes them.
create policy segments_owner_read on transcript_segments
  for select using (user_id = (select auth.uid()));

create policy chunks_owner_read on chunks
  for select using (user_id = (select auth.uid()));

create policy index_versions_read_all on index_versions
  for select using (true);

-- -----------------------------------------------------------------------------
-- search_chunks: hybrid retrieval, fused with Reciprocal Rank Fusion (RRF).
-- Returns CANDIDATES for the cross-encoder reranker (done in app code), so
-- match_count should be larger than what the UI shows (e.g. 50 -> rerank -> 5).
--
-- Runs as the caller (SECURITY INVOKER), so for end users RLS limits results to
-- their own chunks. The eval harness runs as service role and passes p_user_id
-- to scope to the eval corpus.
--
-- NOTE: ts_rank_cd is Postgres's built-in ranking, NOT true BM25. Fine for v0;
-- if exact BM25 matters for the ablation, swap the lexical CTE for an extension
-- (e.g. ParadeDB pg_search) or compute BM25 in Python.
--
-- NOTE (found in testing): an HNSW index scan returns at most hnsw.ef_search
-- candidates (default 40), so with the default the dense branch can't return the
-- 100 it asks for, and filters (user, version) shrink it further. The function
-- therefore pins ef_search and enables iterative scans (pgvector >= 0.8), which
-- keep scanning until enough rows pass the filter. Keep p_match_count * 2 <= ef_search.
-- Postgres only uses HNSW when it's cheaper; for users with few chunks it does
-- an exact scan over their rows instead (observed in testing), which is fine.
-- -----------------------------------------------------------------------------
create or replace function search_chunks(
  p_query_text       text,
  p_query_embedding  extensions.vector(1024),
  p_match_count      int      default 50,
  p_rrf_k            int      default 60,
  p_dense_weight     float8   default 1.0,
  p_lexical_weight   float8   default 1.0,
  p_index_version_id smallint default null,   -- null = active version
  p_user_id          uuid     default null,   -- null = rely on RLS only
  p_video_ids        uuid[]   default null    -- optional: search within specific videos
)
returns table (
  chunk_id      bigint,
  out_video_id  uuid,
  out_start_ms  int,
  out_end_ms    int,
  out_content   text,
  dense_rank    bigint,
  lexical_rank  bigint,
  rrf_score     float8
)
language sql stable
set search_path = public, extensions   -- pinned: resolves <=> and tables regardless of caller
set hnsw.ef_search = 200
set hnsw.iterative_scan = relaxed_order
as $$
  with ver as (
    select coalesce(
      p_index_version_id,
      (select iv.id from index_versions iv where iv.is_active)
    ) as vid
  ),
  -- Filters are repeated in each branch on purpose: a shared CTE referenced
  -- twice gets materialized, and the HNSW / GIN indexes would not be used.
  dense as (
    select s.id,
           row_number() over (order by s.embedding <=> p_query_embedding) as rnk
    from chunks s, ver
    where s.index_version_id = ver.vid
      and (p_user_id   is null or s.user_id  = p_user_id)
      and (p_video_ids is null or s.video_id = any (p_video_ids))
    order by s.embedding <=> p_query_embedding
    limit p_match_count * 2
  ),
  lexical as (
    select s.id,
           row_number() over (order by ts_rank_cd(s.tsv, q.query) desc) as rnk
    from chunks s, ver, websearch_to_tsquery('english', p_query_text) as q(query)
    where s.index_version_id = ver.vid
      and (p_user_id   is null or s.user_id  = p_user_id)
      and (p_video_ids is null or s.video_id = any (p_video_ids))
      and s.tsv @@ q.query
    order by ts_rank_cd(s.tsv, q.query) desc
    limit p_match_count * 2
  )
  select c.id,
         c.video_id,
         c.start_ms,
         c.end_ms,
         c.content,
         d.rnk,
         l.rnk,
         coalesce(p_dense_weight   / (p_rrf_k + d.rnk), 0.0)
       + coalesce(p_lexical_weight / (p_rrf_k + l.rnk), 0.0) as score
  from dense d
  full outer join lexical l on l.id = d.id
  join chunks c on c.id = coalesce(d.id, l.id)
  order by score desc
  limit p_match_count;
$$;
