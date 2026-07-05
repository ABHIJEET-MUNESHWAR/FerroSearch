//! An in-memory [`DocumentStore`] backed by a sharded concurrent map.
//!
//! `DashMap` shards the key space internally, so concurrent readers (result
//! hydration) and writers (indexing) rarely contend — the store never becomes
//! the bottleneck on the query hot path.

use async_trait::async_trait;
use dashmap::DashMap;

use ferrosearch_core::{DocumentStore, PortError};
use ferrosearch_types::{DocId, Document};

/// A concurrent, sharded, in-memory document store.
#[derive(Default)]
pub struct InMemoryDocumentStore {
    docs: DashMap<DocId, Document>,
}

impl InMemoryDocumentStore {
    /// Creates an empty store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

#[async_trait]
impl DocumentStore for InMemoryDocumentStore {
    async fn put(&self, doc: Document) -> Result<(), PortError> {
        self.docs.insert(doc.id, doc);
        Ok(())
    }

    async fn get(&self, id: DocId) -> Result<Option<Document>, PortError> {
        Ok(self.docs.get(&id).map(|r| r.value().clone()))
    }

    async fn count(&self) -> Result<u64, PortError> {
        Ok(self.docs.len() as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn doc(id: u64) -> Document {
        Document::new(DocId(id), format!("ext-{id}"), "t", "body", None).unwrap()
    }

    #[tokio::test]
    async fn put_get_count_roundtrip() {
        let s = InMemoryDocumentStore::new();
        assert_eq!(s.count().await.unwrap(), 0);
        s.put(doc(1)).await.unwrap();
        s.put(doc(2)).await.unwrap();
        assert_eq!(s.count().await.unwrap(), 2);
        assert_eq!(s.get(DocId(1)).await.unwrap().unwrap().id, DocId(1));
        assert!(s.get(DocId(99)).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn put_is_upsert() {
        let s = InMemoryDocumentStore::new();
        s.put(doc(1)).await.unwrap();
        s.put(Document::new(DocId(1), "ext-1", "new", "new body", None).unwrap())
            .await
            .unwrap();
        assert_eq!(s.count().await.unwrap(), 1);
        assert_eq!(s.get(DocId(1)).await.unwrap().unwrap().title, "new");
    }
}
