# FerroSearch

[![CI](https://github.com/ABHIJEET-MUNESHWAR/FerroSearch/actions/workflows/ci.yml/badge.svg)](https://github.com/ABHIJEET-MUNESHWAR/FerroSearch/actions/workflows/ci.yml)
[![stars](https://img.shields.io/github/stars/ABHIJEET-MUNESHWAR/FerroSearch?style=flat)](https://github.com/ABHIJEET-MUNESHWAR/FerroSearch/stargazers)
[![issues](https://img.shields.io/github/issues/ABHIJEET-MUNESHWAR/FerroSearch)](https://github.com/ABHIJEET-MUNESHWAR/FerroSearch/issues)
[![last commit](https://img.shields.io/github/last-commit/ABHIJEET-MUNESHWAR/FerroSearch)](https://github.com/ABHIJEET-MUNESHWAR/FerroSearch/commits)
[![license](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

> A production-grade **hybrid search engine** in Rust: a BM25 lexical inverted
> index and an HNSW approximate-nearest-neighbor vector index, fused with
> **Reciprocal Rank Fusion**, served over a typed GraphQL API with resilience,
> observability, and incremental indexing.

FerroSearch is the flagship of a three-project portfolio targeting search /
information-retrieval infrastructure roles. It demonstrates the core building
blocks of a modern retrieval stack — lexical + dense retrieval, rank fusion,
low-latency serving, and operational hardening — with **zero heavyweight search
dependencies** (the inverted index and HNSW graph are implemented from scratch).

## Table of Contents

- [Highlights](#highlights)
- [Architecture](#architecture)
- [Query Flow](#query-flow)
- [Indexing Flow](#indexing-flow)
- [Crate Layout](#crate-layout)
- [Complexity](#complexity)
- [Quick Start](#quick-start)
- [GraphQL API](#graphql-api)
- [Demo Output](#demo-output)
- [Observability](#observability)
- [Configuration](#configuration)
- [Testing](#testing)
- [Docker](#docker)
- [License](#license)

## Highlights

- **Hybrid retrieval** — BM25 lexical scoring **and** HNSW dense-vector ANN,
  combined with Reciprocal Rank Fusion (RRF) for robust ranking.
- **From-scratch internals** — a positional-free inverted index with BM25
  (`k1`/`b` tunable) and a genuine multi-layer HNSW graph (greedy descent +
  `ef`-bounded best-first search). No `tantivy`, no `faiss`.
- **Incremental indexing** — documents can be re-indexed; the inverted index
  cleanly retracts stale postings so lengths and IDF stay correct.
- **Resilient ingest** — a token-bucket rate limiter guards the write path;
  every fallible boundary returns `Result` (no `unwrap` on runtime paths).
- **Typed GraphQL API** — search queries, index mutations, and a live event
  subscription, with depth/complexity limits.
- **Observable** — structured JSON `tracing` plus Prometheus metrics
  (ingest, query counts by mode, query-latency histogram).
- **Deterministic** — no `rand`; HNSW level assignment and the synthetic corpus
  are seeded, so benchmarks and recall tests are reproducible.

## Architecture

Hexagonal (ports and adapters). The domain core is framework-free; adapters and
the composition root depend inward.

```mermaid
flowchart TD
    Client[GraphQL Client] --> API[ferrosearch-api schema]
    API --> Engine[ferrosearch-core SearchEngine]
    Engine --> Ports{Ports}
    Ports --> Store[InMemoryDocumentStore]
    Ports --> Lex[InvertedIndex BM25]
    Ports --> Vec[HnswIndex ANN]
    Ports --> Bus[BroadcastEventSink]
    Engine --> Limiter[RateLimiter token bucket]
    Node[ferrosearch-node composition root] --> API
    Node --> Telemetry[tracing plus Prometheus]
```

## Query Flow

```mermaid
flowchart LR
    Q[SearchQuery] --> Mode{Mode}
    Mode -->|Lexical| L[BM25 candidates]
    Mode -->|Vector| V[HNSW candidates]
    Mode -->|Hybrid| L
    Mode -->|Hybrid| V
    L --> F[Reciprocal Rank Fusion]
    V --> F
    F --> H[Hydrate top_k from store]
    H --> R[SearchResults with component scores]
    R --> E[Emit QueryServed event]
```

## Indexing Flow

```mermaid
flowchart LR
    D[Document] --> RL{Rate limit}
    RL -->|throttled| T[CoreError Throttled]
    RL -->|ok| Tok[Tokenize]
    Tok --> LI[Lexical index]
    D --> EMB{Has embedding}
    EMB -->|yes| VI[Vector index insert]
    LI --> ST[Store put]
    VI --> ST
    ST --> EV[Emit DocumentIndexed event]
```

## Crate Layout

| Crate | Responsibility | Depends on |
|---|---|---|
| `ferrosearch-types` | Newtypes (`DocId`, `Score`, `Embedding`), `Document`, `SearchQuery`, results, validation errors | — |
| `ferrosearch-resilience` | Clock abstraction, timeout, retry+backoff, circuit breaker, token-bucket rate limiter | — |
| `ferrosearch-core` | Tokenizer, BM25, RRF, ports (traits), `SearchEngine`, domain events | types, resilience |
| `ferrosearch-infra` | Adapters: in-memory store, inverted index, HNSW, broadcast bus, corpus generator | types, core |
| `ferrosearch-api` | async-graphql schema (query / mutation / subscription), DTO mapping | types, core |
| `ferrosearch-node` | Composition root: CLI, wiring, axum server, telemetry, benches | all |

Dependencies point inward; the domain core has no web/db framework dependencies.

## Complexity

`N` = documents, `t` = query terms, `df` = postings per term, `d` = embedding
dimension, `M`/`ef` = HNSW graph degree / search beam.

| Operation | Time | Space |
|---|---|---|
| Tokenize document | `O(L)` in text length | `O(L)` |
| Lexical index insert | `O(u)` unique terms | `O(u)` postings |
| BM25 query | `O(t · df)` | `O(k)` heap |
| HNSW insert | `O(M · ef_construction · log N)` avg | `O(N · M)` graph |
| HNSW query | `O(ef · M · d · log N)` avg | `O(ef)` |
| RRF fusion | `O(c log c)` over candidates `c` | `O(c)` |

## Quick Start

```bash
# Run the test suite
cargo test --workspace --all-features

# Index a synthetic corpus and print sample hybrid results
cargo run --release -p ferrosearch-node -- demo --docs 2000 --queries 5

# Micro-benchmark index + query throughput
cargo run --release -p ferrosearch-node -- bench --docs 4000 --queries 50

# Serve the GraphQL API (optionally seed a corpus)
cargo run --release -p ferrosearch-node -- serve --bind 127.0.0.1:8080 --seed-docs 2000
```

Open `http://127.0.0.1:8080/graphql` for the GraphQL Playground.

## GraphQL API

```graphql
# Index a document (returns the assigned internal id)
mutation {
  indexDocument(input: {
    externalId: "https://example.com/1",
    title: "Rust search infrastructure",
    body: "BM25 inverted index and HNSW vector search fused with RRF.",
    embedding: [0.1, 0.2, 0.3, 0.4]
  })
}

# Hybrid search with component score breakdown
query {
  search(text: "rust vector index", mode: HYBRID, topK: 5) {
    candidatesScored
    elapsedMicros
    mode
    hits { externalId title snippet score lexicalScore vectorScore }
  }
}

# Aggregate index statistics
query { stats { documents vectors lexical { termCount avgDocLen } } }

# Live event stream (WebSocket at /graphql/ws)
subscription { searchEvents { kind docId mode hits elapsedMicros } }
```

## Demo Output

```text
Indexed 800 documents (30 terms).

Query 0: "query cosine dense latency rust fusion" -> 5 hits in 474 us
  1. https://corpus.local/doc/1   score=0.0320 (lex=Some(4.06)  vec=Some(1.00))
  2. https://corpus.local/doc/123 score=0.0258 (lex=Some(3.80)  vec=Some(0.38))
  3. https://corpus.local/doc/715 score=0.0164 (lex=Some(4.38)  vec=None)
  4. https://corpus.local/doc/703 score=0.0161 (lex=None        vec=Some(0.55))
  5. https://corpus.local/doc/788 score=0.0161 (lex=Some(4.16)  vec=None)
```

The document matching **both** lexically and by vector (cosine ≈ 1.0) is fused to
the top by RRF — exactly the behavior hybrid retrieval is designed to produce.

## Observability

- **Tracing** — JSON structured logs via `tracing-subscriber` (`RUST_LOG` /
  `EnvFilter`).
- **Metrics** — Prometheus endpoint at `/metrics`:
  - `ferrosearch_documents_indexed_total` (counter)
  - `ferrosearch_ingest_throttled_total` (counter)
  - `ferrosearch_queries_total{mode}` (counter)
  - `ferrosearch_query_latency_micros` (histogram)

## Configuration

All flags have env fallbacks (see `serve --help`):

| Flag | Env | Default | Meaning |
|---|---|---|---|
| `--bind` | `FERROSEARCH_BIND` | `0.0.0.0:8080` | Listen address |
| `--rate-capacity` | `FERROSEARCH_RATE_CAPACITY` | `8192` | Ingest bucket capacity |
| `--rate-refill` | `FERROSEARCH_RATE_REFILL` | `8192` | Ingest refill/sec |
| `--seed-docs` | `FERROSEARCH_SEED` | `0` | Synthetic docs to seed |
| `--dim` | `FERROSEARCH_DIM` | `32` | Embedding dimension |

## Testing

```bash
cargo test --workspace --all-features
cargo clippy --all-targets --all-features -- -D warnings
cargo fmt --all --check
```

| Crate | Tests | Focus |
|---|---:|---|
| `ferrosearch-types` | 18 | Newtype ordering (NaN handling), validation, cosine |
| `ferrosearch-resilience` | 13 | Timeout, retry, breaker, rate limiter (manual clock) |
| `ferrosearch-core` | 28 | Tokenizer, BM25, RRF, engine hybrid path, throttling |
| `ferrosearch-infra` | 18 | Inverted index retraction, **HNSW recall ≥ 47/50** vs brute force |
| `ferrosearch-api` | 4 | GraphQL index/search/stats/batch resolvers |
| `ferrosearch-node` | 7 | CLI parsing, wiring, seeding, app assembly |
| **Total** | **88** | unit + integration + property |

<details>
<summary>Validated behaviors</summary>

- BM25 ranks a term-dense document above a sparse one for the same query.
- HNSW returns the true nearest neighbor for ≥ 94% of probes (recall test).
- RRF fuses a doc matching both arms above single-arm matches.
- The ingest rate limiter rejects with `CoreError::Throttled` when exhausted.
- Re-indexing a document retracts its old postings (no double counting).

</details>

## Docker

```bash
docker compose up --build ferrosearch
# with Prometheus:
docker compose --profile monitoring up --build
```

The runtime image runs as a non-root user (uid `10001`) on `debian:bookworm-slim`.

## License

MIT © Abhijeet Ashok Muneshwar
