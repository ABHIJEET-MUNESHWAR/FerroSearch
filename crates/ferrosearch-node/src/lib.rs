//! # ferrosearch-node
//!
//! The composition root. It wires the in-memory store, BM25 inverted index,
//! HNSW vector index, broadcast event bus, and rate limiter into a
//! [`ferrosearch_core::SearchEngine`], exposes it over GraphQL/HTTP, and drives
//! the CLI (`serve`, `demo`, `bench`).

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod config;
pub mod startup;
pub mod telemetry;

pub use config::{Cli, Command, ServeArgs};
pub use startup::{build_app, build_engine, AppState};
