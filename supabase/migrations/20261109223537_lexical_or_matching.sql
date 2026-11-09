-- -----------------------------------------------------------------------------
-- search_chunks: match lexical terms with OR by default instead of AND.
--
-- Problem: websearch_to_tsquery joins query words with AND, and the lexical branch
-- filters on `tsv @@ query`, so a chunk only matches if it contains EVERY non-stopword
-- in the query. Natural-language questions ("why does entropy always increase in a
-- closed system") often match nothing, and hybrid search silently becomes dense-only.
--
-- Fix: by default, take the query websearch_to_tsquery builds and turn its ANDs into
-- ORs. Round-tripping through the tsquery text form lets Postgres handle quoting, and
-- quoted phrases still work because they use the phrase operator (<->), not &.
-- Pass p_lexical_match_all => true to get the old AND behavior (for the ablation).
--
-- Known limitation in OR mode: a negated term ("-word") becomes "OR NOT word", which
-- matches almost every chunk. Natural-language queries rarely use it.
--
-- Ranking is unchanged (ts_rank_cd, still NOT BM25). ts_rank_cd has no IDF, so with
-- OR a common word can pull in many weak matches; the RRF fusion and the reranker
-- are expected to absorb that, and the eval compares AND vs OR to check.
--
-- Adding a parameter changes the signature, so the old function is dropped first;
-- otherwise `create or replace` would leave two overloads.
-- -----------------------------------------------------------------------------

-- Load pgvector's library in this session so Postgres knows the hnsw.* settings
-- pinned below. Without it they are unknown placeholders, and only a superuser may
-- pin those on a function ("permission denied to set parameter hnsw.ef_search").
-- The initial migration got this for free by creating the HNSW index first.
select '[0]'::extensions.vector;

drop function if exists search_chunks(
  text, extensions.vector, int, int, float8, float8, smallint, uuid, uuid[]
);

-- Everything not described above (RLS, HNSW settings, RRF) is unchanged from
-- 20261021223401_initial_schema.sql; see the notes there.
create function search_chunks(
  p_query_text        text,
  p_query_embedding   extensions.vector(1024),
  p_match_count       int      default 50,
  p_rrf_k             int      default 60,
  p_dense_weight      float8   default 1.0,
  p_lexical_weight    float8   default 1.0,
  p_index_version_id  smallint default null,   -- null = active version
  p_user_id           uuid     default null,   -- null = rely on RLS only
  p_video_ids         uuid[]   default null,   -- optional: search within specific videos
  p_lexical_match_all boolean  default false   -- true = every query term must match (old behavior)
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
    from chunks s, ver,
         (select case
                   when p_lexical_match_all
                     then websearch_to_tsquery('english', p_query_text)
                   else replace(
                          websearch_to_tsquery('english', p_query_text)::text, ' & ', ' | '
                        )::tsquery
                 end as query) as q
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
