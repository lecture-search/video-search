# 001: Embedding model

**Date:** 2026-11-06  **Author:** Chris Benjamin

## Context

Both pipelines need the same embedding model: ingest embeds chunks, and the query path embeds each search. The project started from the Qwen3 Embedding family, so the open question was which size to use.

Three constraints shaped the choice:

- The schema stores embeddings as `vector(1024)`, and `index_versions.embedding_dim` must equal 1024.
- pgvector's HNSW index on this column has a 2000-dimension limit.
- Query embedding runs on the live path, and we expect it to dominate latency. Where it runs, and whether that machine has a GPU, is still undecided.

## Options considered

Figures come from the [Qwen3-Embedding-0.6B model card](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B), read on 2026-11-06. Retrieval scores are the MTEB (Eng v2) results reported there.

| Model | Native dimensions | MTEB (Eng v2) retrieval |
|---|---|---|
| Qwen3-Embedding-0.6B | 1024 | 61.83 |
| Qwen3-Embedding-4B | 2560 | 68.46 |
| Qwen3-Embedding-8B | 4096 | 69.44 |

We didn't compare models outside the Qwen3 family, and we haven't tested any of these on lecture data.

## Decision

Use `Qwen/Qwen3-Embedding-0.6B` at its native 1024 dimensions. Chris and Zach both confirmed this choice.

- It's the only size whose native output fits the schema and the HNSW limit. The 4B and 8B models would need shortened output or a different index setup.
- It's the smallest model, which should keep query embedding cheaper and leaves more hosting options open.

This choice rests on fit and cost, not on measured retrieval quality on lectures.

## Consequences

- **Lower benchmark score:** 0.6B trails 4B by 6.63 points and 8B by 7.61 points on MTEB (Eng v2) retrieval. That benchmark is general-purpose, so the gap on lecture transcripts is unknown.
- **Changing models:** any model change means a full re-index under a new `index_versions` row, and a different output size also needs a new migration. The card lists custom output sizes as supported for all three models, so a 4B model shortened to 1024 dimensions might fit the current schema. The card gives no range for 4B, so that needs checking first.
- **Query instruction:** documents are embedded as-is, and queries get an instruction. The card reports that leaving it out typically costs 1% to 5% in retrieval performance.
- **Prompt format:** the card's Transformers and vLLM examples use `Query:{query}` with no space, while its TEI example and `docs/DATA_CONTRACT.md` use a space. Settle this when writing `common/embeddings.py`.
- **Normalization:** the contract requires L2-normalized embeddings, but the card's vLLM example doesn't normalize its output. The wrapper should normalize explicitly.

## Eval results

Not measured yet. Add recall@1, recall@5, MRR and p95 query latency once the eval harness runs, and revisit this decision if they suggest a larger model is worth the cost.
