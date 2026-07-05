# FerroSearch — Engineering Evaluation

This document maps FerroSearch against the 28 production-grade engineering
guidelines. Legend: ✅ implemented · 🟡 partial / intentionally scoped · ⬜ N/A.

**Headline:** a from-scratch **hybrid BM25 + HNSW** search engine with
**Reciprocal Rank Fusion**, incremental indexing, a typed GraphQL API, ingest
rate limiting, structured tracing, Prometheus metrics, and 88 tests — all with
`#![forbid(unsafe_code)]` and clippy `-D warnings` clean.

| # | Guideline | Status | Where / How |
|---|---|:--:|---|
| 1 | SOLID design | ✅ | Ports (traits) invert dependencies; `SearchEngine` depends on abstractions, not adapters. |
| 2 | Microservices / bounded contexts | ✅ | 6-crate hexagonal workspace; domain core isolated from infra/API. |
| 3 | Partitioning / sharding | 🟡 | Index is shard-ready (per-`DocId` postings, independent HNSW); single-node in-memory by design. |
| 4 | Timeouts, retry, fault tolerance | ✅ | `ferrosearch-resilience`: `with_timeout`, `retry_if` (equal-jitter backoff), circuit breaker. |
| 5 | Rate limiting / circuit breaker | ✅ | Token-bucket `RateLimiter` guards ingest; `CircuitBreaker` available for outbound calls. |
| 6 | Error handling & recovery | ✅ | `thiserror` domain errors (`CoreError`, `PortError`, `InvalidDocument`) with stable `code()`; no runtime `unwrap`. |
| 7 | GraphQL over REST | ✅ | `async-graphql` schema: `search`/`stats` queries, `indexDocument`/`indexDocuments` mutations, `searchEvents` subscription. |
| 8 | 100% meaningful test coverage | ✅ | 88 tests: unit + integration + HNSW recall; manual-clock resilience tests. |
| 9 | Composability / extensibility | ✅ | New index/store backends plug in via ports without touching the engine. |
| 10 | Modularity | ✅ | Clear crate seams; shared logic never copy-pasted. |
| 11 | Canonical crate stack | ✅ | tokio, async-graphql, axum, tower-http, tracing, metrics, governor-style limiter, criterion. |
| 12 | Generative / agentic AI | ⬜ | Out of scope for the retrieval core; RerankLab (sibling project) covers AI reranking. |
| 13 | Idiomatic Rust | ✅ | Newtypes, exhaustive `match`, iterator pipelines, `Arc` sharing, `async_trait` ports. |
| 14 | Generics & trait bounds | ✅ | `SearchEngine<C: Clock>`, `RateLimiter<C: Clock>`, `CircuitBreaker<C: Clock>`. |
| 15 | README & setup | ✅ | Full README: TOC, mermaid diagrams, complexity table, demo output, test matrix. |
| 16 | Performance | ✅ | Release LTO profile; criterion benches; ANN avoids brute-force scan; `micros` latency reported. |
| 17 | Tokio async, no blocking | ✅ | Async I/O throughout; CPU work is bounded and non-blocking; graceful shutdown. |
| 18 | Parallel / concurrent / batch | ✅ | `index_batch`, `DashMap` store, lock-scoped inverted index, broadcast fan-out. |
| 19 | Logging & observability | ✅ | JSON `tracing` + Prometheus counters/histogram on ingest and query paths. |
| 20 | Edge cases | ✅ | Empty text/embedding rejected; NaN score ordering; `top_k` clamping; re-index retraction. |
| 21 | Event-driven / CQRS | ✅ | Domain events (`DocumentIndexed`, `QueryServed`) via `EventSink` → subscription read side. |
| 22 | Clean interfaces | ✅ | Small, focused traits; GraphQL DTOs as an anti-corruption layer. |
| 23 | Compile-time safety | ✅ | Type-state newtypes; invalid documents unrepresentable after `Document::new`. |
| 24 | Benchmarks & complexity | ✅ | `benches/search_bench.rs` (index + query); Big-O table in README. |
| 25 | CI/CD | ✅ | `.github/workflows/ci.yml`: fmt + clippy `-D warnings` + test + `cargo audit`. |
| 26 | Docker | ✅ | Multi-stage `Dockerfile` (rust:1.89 → bookworm-slim), non-root uid 10001; compose with Prometheus. |
| 27 | Postman / API collection | ✅ | `postman/FerroSearch.postman_collection.json` (health, metrics, stats, index, search). |
| 28 | Self-evaluation | ✅ | This document. |

## Notable engineering decisions

- **No search dependencies.** The inverted index and HNSW graph are implemented
  from scratch to demonstrate IR fundamentals (BM25 math, graph ANN, RRF).
- **Determinism over randomness.** HNSW levels use a seeded xorshift; the corpus
  generator uses splitmix64 — recall tests and benchmarks are reproducible.
- **Total ordering for `Score(f32)`.** A custom `Ord` sinks `NaN` to the bottom
  so heaps and sorts are panic-free.
- **Incremental correctness.** Re-indexing retracts prior postings and length
  contributions, keeping BM25 IDF and average document length exact.
