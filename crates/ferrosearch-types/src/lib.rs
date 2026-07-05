//! # ferrosearch-types
//!
//! Pure, dependency-light domain vocabulary for FerroSearch. These types encode
//! the invariants of the search domain (non-empty documents, matching embedding
//! dimensions, bounded top-k) at the type level so an invalid state cannot be
//! constructed. No I/O, no framework dependencies.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod document;
pub mod error;
pub mod ids;
pub mod query;

pub use document::{Document, Embedding};
pub use error::InvalidDocument;
pub use ids::{DocId, ExternalId, Score, TermId};
pub use query::{SearchHit, SearchMode, SearchQuery, SearchResults};
