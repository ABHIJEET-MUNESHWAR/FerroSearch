//! Ports: the traits adapters must implement. The engine depends only on these,
//! never on concrete infrastructure (hexagonal / ports-and-adapters).

use async_trait::async_trait;
use futures::stream::BoxStream;

use ferrosearch_types::{DocId, Document, Embedding, Score};

use crate::error::PortError;
use crate::event::SearchEvent;

/// Summary statistics of the lexical index.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LexicalStats {
    /// Number of indexed documents.
    pub doc_count: u64,
    /// Number of distinct terms in the dictionary.
    pub term_count: u64,
    /// Average document length in tokens.
    pub avg_doc_len: f32,
}

/// Persistent (or in-memory) store of full documents, keyed by [`DocId`], used
/// to hydrate result hits after ranking.
#[async_trait]
pub trait DocumentStore: Send + Sync {
    /// Upserts a document.
    async fn put(&self, doc: Document) -> Result<(), PortError>;

    /// Fetches a document by id.
    async fn get(&self, id: DocId) -> Result<Option<Document>, PortError>;

    /// Total number of stored documents.
    async fn count(&self) -> Result<u64, PortError>;
}

/// The lexical (BM25) inverted index adapter.
#[async_trait]
pub trait LexicalIndex: Send + Sync {
    /// Indexes a document's tokens under its id.
    async fn index(&self, id: DocId, tokens: &[String]) -> Result<(), PortError>;

    /// Returns up to `top_k` `(DocId, bm25_score)` pairs for the query tokens,
    /// best-first.
    async fn search(
        &self,
        query_tokens: &[String],
        top_k: usize,
    ) -> Result<Vec<(DocId, Score)>, PortError>;

    /// Current index statistics.
    async fn stats(&self) -> Result<LexicalStats, PortError>;
}

/// The dense-vector ANN index adapter (e.g. HNSW).
#[async_trait]
pub trait VectorIndex: Send + Sync {
    /// Inserts (or replaces) a document's embedding.
    async fn insert(&self, id: DocId, embedding: Embedding) -> Result<(), PortError>;

    /// Returns up to `top_k` `(DocId, cosine_score)` pairs nearest to `query`,
    /// best-first.
    async fn search(
        &self,
        query: &Embedding,
        top_k: usize,
    ) -> Result<Vec<(DocId, Score)>, PortError>;

    /// Number of vectors indexed.
    async fn len(&self) -> Result<u64, PortError>;

    /// Whether the index currently holds no vectors.
    ///
    /// # Errors
    /// Propagates any error from [`VectorIndex::len`].
    async fn is_empty(&self) -> Result<bool, PortError> {
        Ok(self.len().await? == 0)
    }
}

/// A sink for domain events (write side of CQRS).
#[async_trait]
pub trait EventSink: Send + Sync {
    /// Publishes an event. Never fails the caller's critical path.
    async fn publish(&self, event: SearchEvent);
}

/// A subscribable stream of domain events (read side of CQRS).
pub trait SearchEventStream: Send + Sync {
    /// Subscribes to future events.
    fn subscribe(&self) -> BoxStream<'static, SearchEvent>;
}

#[cfg(test)]
mod automock {
    use super::*;
    use mockall::mock;

    // Compile-time proof the traits are object-safe and mockable.
    mock! {
        pub Store {}
        #[async_trait]
        impl DocumentStore for Store {
            async fn put(&self, doc: Document) -> Result<(), PortError>;
            async fn get(&self, id: DocId) -> Result<Option<Document>, PortError>;
            async fn count(&self) -> Result<u64, PortError>;
        }
    }

    #[test]
    fn stats_is_copy() {
        let s = LexicalStats {
            doc_count: 1,
            term_count: 2,
            avg_doc_len: 3.0,
        };
        let t = s;
        assert_eq!(s, t);
    }
}
