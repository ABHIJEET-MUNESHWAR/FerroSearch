//! Domain events emitted by the engine (the write side of the CQRS split).

use chrono::{DateTime, Utc};
use ferrosearch_types::{DocId, SearchMode};
use serde::{Deserialize, Serialize};

/// An event describing a state change or query in the search system. Consumers
/// (subscriptions, audit sinks, metrics) react to these without coupling to the
/// engine internals.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum SearchEvent {
    /// A document was indexed (or re-indexed).
    DocumentIndexed {
        /// The internal id.
        doc_id: DocId,
        /// Whether the document carried an embedding (entered the vector index).
        vectorized: bool,
        /// When it happened.
        at: DateTime<Utc>,
    },
    /// A query was served.
    QueryServed {
        /// The retrieval mode used.
        mode: SearchMode,
        /// Number of hits returned.
        hits: usize,
        /// Server-side latency in microseconds.
        elapsed_micros: u64,
        /// When it happened.
        at: DateTime<Utc>,
    },
}

impl SearchEvent {
    /// Stable kind label for metrics.
    #[must_use]
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::DocumentIndexed { .. } => "document_indexed",
            Self::QueryServed { .. } => "query_served",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinds() {
        let a = SearchEvent::DocumentIndexed {
            doc_id: DocId(1),
            vectorized: true,
            at: Utc::now(),
        };
        assert_eq!(a.kind(), "document_indexed");
        let b = SearchEvent::QueryServed {
            mode: SearchMode::Hybrid,
            hits: 3,
            elapsed_micros: 50,
            at: Utc::now(),
        };
        assert_eq!(b.kind(), "query_served");
    }

    #[test]
    fn serializes_with_tag() {
        let a = SearchEvent::DocumentIndexed {
            doc_id: DocId(1),
            vectorized: false,
            at: Utc::now(),
        };
        let json = serde_json::to_string(&a).unwrap();
        assert!(json.contains("\"event\":\"document_indexed\""));
    }
}
