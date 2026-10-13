# Lecture Search

**Semantic search over lecture recordings.** Ask a question in plain language and jump straight to the moment in a lecture where it's answered.

![Status](https://img.shields.io/badge/status-early%20development-orange)
![License: MIT](https://img.shields.io/badge/license-MIT-blue)

> **Status:** Early development. The architecture and interfaces below describe the target design and will change as the project matures.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Evaluation](#evaluation)
- [Data & Privacy](#data--privacy)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [Team](#team)
- [Acknowledgments](#acknowledgments)
- [License](#license)

---

## Overview

Lecture recordings are long, dense, and hard to navigate. Finding the five minutes where a concept was explained usually means scrubbing through an hour of video. Searching captions for keywords only helps if you already know the exact words the instructor used.

Lecture Search treats each lecture as a searchable index of timestamped segments. A natural-language query such as _"why does gradient descent need a learning rate schedule?"_ returns a ranked list of moments across your lectures, and each result links directly to its timestamp.

## Features

Planned for the first release:

- **Bring your own lectures.** Upload your own lecture videos; nothing is pulled from institutional archives.
- **Natural-language queries.** Search by meaning, not just exact keywords.
- **Hybrid retrieval.** Dense embeddings and BM25 lexical search are combined, so you get both semantic matches and exact-term precision (names, formulas, jargon).
- **Cross-encoder reranking.** Top candidates are reordered by a cross-encoder for higher precision.
- **Timestamped results.** Every hit points to a specific segment of a specific lecture.
- **Reproducible evaluation.** Retrieval quality and latency are measured against a hand-labeled benchmark.

## Architecture

The system is split into two independent pipelines: an **offline ingest pipeline** that processes uploaded lectures once, and a **live query path** that serves searches with low latency.

```mermaid
flowchart LR
    subgraph Ingest["Offline Ingest Pipeline"]
        A[Lecture video upload] --> B[Audio extraction]
        B --> C[Speech-to-text<br/>with timestamps]
        C --> D[Chunking into<br/>timestamped segments]
        D --> E[Dense embeddings<br/>Qwen3]
        D --> F[BM25 index]
    end

    subgraph Query["Live Query Path"]
        Q[User query] --> G[Query embedding]
        G --> H[Dense retrieval]
        Q --> I[BM25 retrieval]
        H --> J[Score fusion]
        I --> J
        J --> K[Cross-encoder<br/>reranking]
        K --> L[Ranked timestamped<br/>results]
    end

    E -. vector index .-> H
    F -. lexical index .-> I
```

**Ingest pipeline:** extracts audio, transcribes it with word-level timestamps, splits the transcript into overlapping segments, and writes both a vector index and a BM25 index.

**Query path:** embeds the query, retrieves candidates from both indexes, fuses the scores, reranks the top candidates with a cross-encoder, and returns timestamped segments.

## Tech Stack

| Component              | Choice                    |
| ---------------------- | ------------------------- |
| Language               | Python                    |
| Embeddings             | Qwen3 Embedding family    |
| Lexical retrieval      | BM25                      |
| Reranking              | Cross-encoder (model TBD) |
| Speech-to-text         | TBD                       |
| Vector index           | TBD                       |
| Audio/video processing | TBD                       |

## Repository Structure

```
lecture-search/
├── ingest/          # Offline pipeline: transcription, chunking, embedding, indexing
├── query/           # Live query path: retrieval, fusion, reranking, API
├── eval/            # Labeled benchmark and evaluation scripts
├── docs/            # Design notes and architecture decisions
├── LICENSE
└── README.md
```

## Getting Started

> Setup instructions will be finalized once the first pipeline stages land. The steps below show the intended workflow.

### Prerequisites

- Python 3.x
- Git

### Installation

```bash
git clone https://github.com/lecture-search/lecture-search.git
cd lecture-search
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Usage

Coming soon: commands for ingesting a lecture and running a query.

## Evaluation

Retrieval quality is measured against a **hand-labeled benchmark of 100–200 query → timestamp pairs**, built from real questions about real lectures. The benchmark is built first, before tuning, so that every reported number is grounded in labeled data.

| Metric          | Definition                                                           |
| --------------- | -------------------------------------------------------------------- |
| **Recall@1**    | Share of queries where the top result contains the correct moment    |
| **Recall@5**    | Share of queries where a correct moment appears in the top 5 results |
| **p95 latency** | 95th-percentile end-to-end query time                                |

Formally, for a query set $Q$:

$$
\text{Recall@}k = \frac{1}{|Q|} \sum_{q \in Q} \mathbb{1}\left[\text{rank}(q) \le k\right]
$$

Here $\text{rank}(q)$ is the position of the first retrieved segment that matches the labeled timestamp within a tolerance window (window size TBD).

### Results

| Configuration   | Recall@1 | Recall@5 | p95 latency |
| --------------- | -------- | -------- | ----------- |
| BM25 only       | —        | —        | —           |
| Dense only      | —        | —        | —           |
| Hybrid          | —        | —        | —           |
| Hybrid + rerank | —        | —        | —           |

_Results will be published as each configuration is benchmarked._

## Data & Privacy

- Users upload their own lecture recordings. The project does **not** access or scrape institutional lecture archives.
- Lecture videos, transcripts, and generated indexes are **not committed** to this repository.

## Roadmap

- [ ] Build the hand-labeled evaluation set
- [ ] Ingest MVP: transcription, chunking, indexing
- [ ] Query MVP: dense retrieval, end to end
- [ ] Add BM25 and score fusion
- [ ] Add cross-encoder reranking
- [ ] Benchmark all configurations and publish results
- [ ] Upload and search interface

## Contributing

This project is developed by a two-person team. All changes go through feature branches and pull requests into `main`:

1. Create a branch: `git checkout -b feature/short-description`
2. Commit with clear messages
3. Open a pull request and request a review from the other maintainer

## Team

| Name              | Role                                               | GitHub                                                  |
| ----------------- | -------------------------------------------------- | ------------------------------------------------------- |
| Chris Benjamin    | Query path: retrieval, fusion, reranking           | [@Christopher-Benjamin](https://github.com/your-handle) |
| Zachary Ourfalian | Ingest pipeline: transcription, chunking, indexing | [@ourfalianZach](https://github.com/zach-handle)        |

## Acknowledgments

Developed as an honors capstone project through the Campuswide Honors Collegium at the University of California, Irvine, with faculty advising from Kalev Kask (Department of Computer Science).

## License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for details.
