//! # ferrosearch-core
//!
//! The framework-free domain core of FerroSearch. It owns the pure retrieval
//! algorithms — tokenization, BM25 lexical scoring, and Reciprocal Rank Fusion
//! — plus the ports (traits) that adapters implement and the [`SearchEngine`]
//! that orchestrates indexing and hybrid query serving with resilience.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod bm25;
pub mod config;
pub mod engine;
pub mod error;
pub mod event;
pub mod fusion;
pub mod ports;
pub mod text;

pub use bm25::Bm25Params;
pub use config::SearchConfig;
pub use engine::SearchEngine;
pub use error::{CoreError, PortError};
pub use event::SearchEvent;
pub use fusion::reciprocal_rank_fusion;
pub use ports::{
    DocumentStore, EventSink, LexicalIndex, LexicalStats, SearchEventStream, VectorIndex,
};
pub use text::tokenize;
