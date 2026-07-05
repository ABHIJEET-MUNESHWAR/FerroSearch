//! A BM25 inverted index adapter.
//!
//! The index maps each term to a posting list of `(DocId, term_frequency)`
//! pairs and maintains per-document lengths plus the running total so the
//! average document length (needed by BM25 length normalization) is `O(1)` to
//! read. Re-indexing a document cleanly retracts its previous postings, so the
//! structure supports incremental updates — a requirement for search freshness.

use std::collections::HashMap;

use async_trait::async_trait;
use parking_lot::RwLock;

use ferrosearch_core::{Bm25Params, LexicalIndex, LexicalStats, PortError};
use ferrosearch_types::{DocId, Score};

#[derive(Default)]
struct Inner {
    /// term -> posting list of (doc, term-frequency)
    postings: HashMap<String, Vec<(DocId, u32)>>,
    /// doc -> length in tokens
    doc_len: HashMap<DocId, u32>,
    /// doc -> distinct terms it contributed (for clean retraction on re-index)
    doc_terms: HashMap<DocId, Vec<String>>,
    /// running sum of all document lengths
    total_len: u64,
}

/// A thread-safe BM25 inverted index.
pub struct InvertedIndex {
    inner: RwLock<Inner>,
    params: Bm25Params,
}

impl Default for InvertedIndex {
    fn default() -> Self {
        Self::new(Bm25Params::default())
    }
}

impl InvertedIndex {
    /// Creates an empty index with the given BM25 parameters.
    #[must_use]
    pub fn new(params: Bm25Params) -> Self {
        Self {
            inner: RwLock::new(Inner::default()),
            params,
        }
    }

    fn retract(inner: &mut Inner, id: DocId) {
        if let Some(terms) = inner.doc_terms.remove(&id) {
            for term in terms {
                if let Some(list) = inner.postings.get_mut(&term) {
                    list.retain(|(d, _)| *d != id);
                    if list.is_empty() {
                        inner.postings.remove(&term);
                    }
                }
            }
        }
        if let Some(len) = inner.doc_len.remove(&id) {
            inner.total_len = inner.total_len.saturating_sub(u64::from(len));
        }
    }
}

#[async_trait]
impl LexicalIndex for InvertedIndex {
    async fn index(&self, id: DocId, tokens: &[String]) -> Result<(), PortError> {
        let mut tf: HashMap<&String, u32> = HashMap::new();
        for t in tokens {
            *tf.entry(t).or_insert(0) += 1;
        }

        let mut inner = self.inner.write();
        // Clean re-index: retract any prior version first (idempotent upsert).
        Self::retract(&mut inner, id);

        let doc_len = tokens.len() as u32;
        inner.doc_len.insert(id, doc_len);
        inner.total_len += u64::from(doc_len);

        let mut distinct = Vec::with_capacity(tf.len());
        for (term, freq) in tf {
            inner
                .postings
                .entry(term.clone())
                .or_default()
                .push((id, freq));
            distinct.push(term.clone());
        }
        inner.doc_terms.insert(id, distinct);
        Ok(())
    }

    async fn search(
        &self,
        query_tokens: &[String],
        top_k: usize,
    ) -> Result<Vec<(DocId, Score)>, PortError> {
        let inner = self.inner.read();
        let n_docs = inner.doc_len.len() as u64;
        if n_docs == 0 {
            return Ok(Vec::new());
        }
        let avgdl = inner.total_len as f32 / n_docs as f32;

        // Dedup query terms; a repeated query term should not double-count df.
        let mut seen = std::collections::HashSet::new();
        let mut acc: HashMap<DocId, f32> = HashMap::new();
        for term in query_tokens {
            if !seen.insert(term) {
                continue;
            }
            let Some(list) = inner.postings.get(term) else {
                continue;
            };
            let df = list.len() as u64;
            for (doc_id, tf) in list {
                let doc_len = inner.doc_len.get(doc_id).copied().unwrap_or(0);
                let s = self.params.term_score(*tf, df, n_docs, doc_len, avgdl);
                *acc.entry(*doc_id).or_insert(0.0) += s;
            }
        }

        let mut scored: Vec<(DocId, Score)> = acc.into_iter().map(|(d, s)| (d, Score(s))).collect();
        scored.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        scored.truncate(top_k);
        Ok(scored)
    }

    async fn stats(&self) -> Result<LexicalStats, PortError> {
        let inner = self.inner.read();
        let doc_count = inner.doc_len.len() as u64;
        let avg_doc_len = if doc_count == 0 {
            0.0
        } else {
            inner.total_len as f32 / doc_count as f32
        };
        Ok(LexicalStats {
            doc_count,
            term_count: inner.postings.len() as u64,
            avg_doc_len,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrosearch_core::tokenize;

    async fn index_text(idx: &InvertedIndex, id: u64, text: &str) {
        idx.index(DocId(id), &tokenize(text)).await.unwrap();
    }

    #[tokio::test]
    async fn ranks_by_relevance() {
        let idx = InvertedIndex::default();
        index_text(&idx, 1, "the rust programming language is fast and safe").await;
        index_text(&idx, 2, "python is a scripting language").await;
        index_text(&idx, 3, "rust rust rust systems programming").await;

        let hits = idx.search(&tokenize("rust programming"), 10).await.unwrap();
        // Doc 3 repeats "rust" and is short -> should rank first.
        assert_eq!(hits[0].0, DocId(3));
        assert!(hits.iter().any(|(d, _)| *d == DocId(1)));
        // Doc 2 has no query terms -> absent.
        assert!(!hits.iter().any(|(d, _)| *d == DocId(2)));
    }

    #[tokio::test]
    async fn respects_top_k() {
        let idx = InvertedIndex::default();
        for i in 0..10 {
            index_text(&idx, i, "common term here").await;
        }
        let hits = idx.search(&tokenize("common"), 3).await.unwrap();
        assert_eq!(hits.len(), 3);
    }

    #[tokio::test]
    async fn reindex_retracts_old_postings() {
        let idx = InvertedIndex::default();
        index_text(&idx, 1, "alpha beta gamma").await;
        // Re-index doc 1 without "alpha".
        index_text(&idx, 1, "delta epsilon").await;
        let hits = idx.search(&tokenize("alpha"), 10).await.unwrap();
        assert!(hits.is_empty(), "old term should be retracted");
        let hits = idx.search(&tokenize("delta"), 10).await.unwrap();
        assert_eq!(hits[0].0, DocId(1));
        // Stats should still count exactly one document.
        assert_eq!(idx.stats().await.unwrap().doc_count, 1);
    }

    #[tokio::test]
    async fn empty_index_returns_no_hits() {
        let idx = InvertedIndex::default();
        assert!(idx
            .search(&tokenize("anything"), 5)
            .await
            .unwrap()
            .is_empty());
    }

    #[tokio::test]
    async fn stats_track_terms_and_avg_len() {
        let idx = InvertedIndex::default();
        index_text(&idx, 1, "one two three").await;
        index_text(&idx, 2, "four five").await;
        let s = idx.stats().await.unwrap();
        assert_eq!(s.doc_count, 2);
        assert!(s.avg_doc_len > 2.0 && s.avg_doc_len < 3.0);
        assert_eq!(s.term_count, 5);
    }
}
