//! # ferrosearch-infra
//!
//! Concrete adapters implementing the [`ferrosearch_core`] ports: an in-memory
//! document store, a BM25 inverted index, an HNSW approximate-nearest-neighbor
//! vector index, a broadcast event bus, and a deterministic corpus generator
//! for demos and benchmarks.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod bus;
pub mod generator;
pub mod hnsw;
pub mod inverted;
pub mod store;

pub use bus::BroadcastEventSink;
pub use generator::CorpusGenerator;
pub use hnsw::{HnswConfig, HnswIndex};
pub use inverted::InvertedIndex;
pub use store::InMemoryDocumentStore;
