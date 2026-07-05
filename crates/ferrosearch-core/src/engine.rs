//! The hybrid search engine: the composition of lexical + vector retrieval with
//! resilience (rate-limited ingest), CQRS event emission, and observability.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use ferrosearch_resilience::{Clock, RateLimiter, SystemClock};
use ferrosearch_types::{
    DocId, Document, Score, SearchHit, SearchMode, SearchQuery, SearchResults,
};

use crate::config::SearchConfig;
use crate::error::CoreError;
use crate::event::SearchEvent;
use crate::fusion::reciprocal_rank_fusion;
use crate::ports::{DocumentStore, EventSink, LexicalIndex, LexicalStats, VectorIndex};
use crate::text::tokenize;

/// Aggregate engine statistics for the `stats` query.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngineStats {
    /// Stored document count.
    pub documents: u64,
    /// Vectors in the ANN index.
    pub vectors: u64,
    /// Lexical index statistics.
    pub lexical: LexicalStats,
}

/// The hybrid search engine. Cloneable (all fields are `Arc`), so it can be
/// shared across request handlers cheaply.
#[derive(Clone)]
pub struct SearchEngine<C: Clock = SystemClock> {
    store: Arc<dyn DocumentStore>,
    lexical: Arc<dyn LexicalIndex>,
    vector: Arc<dyn VectorIndex>,
    events: Arc<dyn EventSink>,
    limiter: RateLimiter<C>,
    config: SearchConfig,
}

impl<C: Clock> SearchEngine<C> {
    /// Wires an engine from its ports and a rate limiter.
    pub fn new(
        store: Arc<dyn DocumentStore>,
        lexical: Arc<dyn LexicalIndex>,
        vector: Arc<dyn VectorIndex>,
        events: Arc<dyn EventSink>,
        limiter: RateLimiter<C>,
        config: SearchConfig,
    ) -> Self {
        Self {
            store,
            lexical,
            vector,
            events,
            limiter,
            config,
        }
    }

    /// Indexes one document across the store, lexical index, and (if it carries
    /// an embedding) the vector index, then emits a `DocumentIndexed` event.
    ///
    /// # Errors
    /// - [`CoreError::Throttled`] if the ingest rate limit is exceeded.
    /// - [`CoreError::Port`] if a downstream adapter fails.
    pub async fn index_document(&self, doc: Document) -> Result<(), CoreError> {
        if !self.limiter.try_acquire() {
            metrics::counter!("ferrosearch_ingest_throttled_total").increment(1);
            return Err(CoreError::Throttled);
        }

        let tokens = tokenize(&doc.indexable_text());
        self.lexical.index(doc.id, &tokens).await?;

        let vectorized = doc.embedding.is_some();
        if let Some(embedding) = doc.embedding.clone() {
            self.vector.insert(doc.id, embedding).await?;
        }

        let doc_id = doc.id;
        self.store.put(doc).await?;

        self.events
            .publish(SearchEvent::DocumentIndexed {
                doc_id,
                vectorized,
                at: chrono::Utc::now(),
            })
            .await;
        metrics::counter!("ferrosearch_documents_indexed_total").increment(1);
        Ok(())
    }

    /// Indexes a batch of documents sequentially, short-circuiting on the first
    /// error. Returns the number indexed.
    ///
    /// # Errors
    /// Propagates the first [`CoreError`] encountered.
    pub async fn index_batch(&self, docs: Vec<Document>) -> Result<usize, CoreError> {
        let mut n = 0;
        for doc in docs {
            self.index_document(doc).await?;
            n += 1;
        }
        Ok(n)
    }

    /// Serves a query according to its [`SearchMode`], hydrating hits from the
    /// document store and emitting a `QueryServed` event.
    ///
    /// # Errors
    /// [`CoreError::Port`] if a retrieval adapter or the store fails.
    pub async fn search(&self, query: &SearchQuery) -> Result<SearchResults, CoreError> {
        let started = Instant::now();
        let pool = self.config.candidate_pool(query.top_k);

        let lexical_hits = self.lexical_arm(query, pool).await?;
        let vector_hits = self.vector_arm(query, pool).await?;

        // Component score lookups for annotating fused hits.
        let lex_scores: HashMap<DocId, Score> = lexical_hits.iter().copied().collect();
        let vec_scores: HashMap<DocId, Score> = vector_hits.iter().copied().collect();

        let ranked: Vec<(DocId, Score)> = match query.mode {
            SearchMode::Lexical => lexical_hits,
            SearchMode::Vector => vector_hits,
            SearchMode::Hybrid => {
                reciprocal_rank_fusion(&[lexical_hits, vector_hits], self.config.rrf_k)
            }
        };

        let candidates_scored = ranked.len();
        let mut hits = Vec::with_capacity(query.top_k.min(ranked.len()));
        for (doc_id, score) in ranked.into_iter().take(query.top_k) {
            if let Some(doc) = self.store.get(doc_id).await? {
                hits.push(SearchHit {
                    doc_id,
                    external_id: doc.external_id.clone(),
                    title: doc.title.clone(),
                    snippet: doc.snippet(self.config.snippet_len),
                    score,
                    lexical_score: lex_scores.get(&doc_id).copied(),
                    vector_score: vec_scores.get(&doc_id).copied(),
                });
            }
        }

        let elapsed_micros = started.elapsed().as_micros() as u64;
        self.events
            .publish(SearchEvent::QueryServed {
                mode: query.mode,
                hits: hits.len(),
                elapsed_micros,
                at: chrono::Utc::now(),
            })
            .await;
        metrics::counter!("ferrosearch_queries_total", "mode" => query.mode.name()).increment(1);
        metrics::histogram!("ferrosearch_query_latency_micros").record(elapsed_micros as f64);

        Ok(SearchResults {
            hits,
            candidates_scored,
            elapsed_micros,
            mode: query.mode,
        })
    }

    async fn lexical_arm(
        &self,
        query: &SearchQuery,
        pool: usize,
    ) -> Result<Vec<(DocId, Score)>, CoreError> {
        if matches!(query.mode, SearchMode::Vector) {
            return Ok(Vec::new());
        }
        let tokens = tokenize(&query.text);
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        Ok(self.lexical.search(&tokens, pool).await?)
    }

    async fn vector_arm(
        &self,
        query: &SearchQuery,
        pool: usize,
    ) -> Result<Vec<(DocId, Score)>, CoreError> {
        if matches!(query.mode, SearchMode::Lexical) {
            return Ok(Vec::new());
        }
        match &query.embedding {
            Some(embedding) => Ok(self.vector.search(embedding, pool).await?),
            None => Ok(Vec::new()),
        }
    }

    /// Collects aggregate statistics.
    ///
    /// # Errors
    /// [`CoreError::Port`] if an adapter fails.
    pub async fn stats(&self) -> Result<EngineStats, CoreError> {
        Ok(EngineStats {
            documents: self.store.count().await?,
            vectors: self.vector.len().await?,
            lexical: self.lexical.stats().await?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use ferrosearch_resilience::ManualClock;
    use ferrosearch_types::Embedding;
    use futures::stream::BoxStream;
    use parking_lot::Mutex;

    use crate::error::PortError;
    use crate::ports::SearchEventStream;

    #[derive(Default)]
    struct MemStore {
        docs: Mutex<HashMap<DocId, Document>>,
    }
    #[async_trait]
    impl DocumentStore for MemStore {
        async fn put(&self, doc: Document) -> Result<(), PortError> {
            self.docs.lock().insert(doc.id, doc);
            Ok(())
        }
        async fn get(&self, id: DocId) -> Result<Option<Document>, PortError> {
            Ok(self.docs.lock().get(&id).cloned())
        }
        async fn count(&self) -> Result<u64, PortError> {
            Ok(self.docs.lock().len() as u64)
        }
    }

    #[derive(Default)]
    struct MemLexical {
        // doc_id -> tokens
        docs: Mutex<HashMap<DocId, Vec<String>>>,
    }
    #[async_trait]
    impl LexicalIndex for MemLexical {
        async fn index(&self, id: DocId, tokens: &[String]) -> Result<(), PortError> {
            self.docs.lock().insert(id, tokens.to_vec());
            Ok(())
        }
        async fn search(
            &self,
            query_tokens: &[String],
            top_k: usize,
        ) -> Result<Vec<(DocId, Score)>, PortError> {
            let docs = self.docs.lock();
            let mut scored: Vec<(DocId, Score)> = docs
                .iter()
                .filter_map(|(id, toks)| {
                    let overlap = toks.iter().filter(|t| query_tokens.contains(t)).count();
                    if overlap > 0 {
                        Some((*id, Score(overlap as f32)))
                    } else {
                        None
                    }
                })
                .collect();
            scored.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            scored.truncate(top_k);
            Ok(scored)
        }
        async fn stats(&self) -> Result<LexicalStats, PortError> {
            Ok(LexicalStats {
                doc_count: self.docs.lock().len() as u64,
                term_count: 0,
                avg_doc_len: 0.0,
            })
        }
    }

    #[derive(Default)]
    struct MemVector {
        vecs: Mutex<HashMap<DocId, Embedding>>,
    }
    #[async_trait]
    impl VectorIndex for MemVector {
        async fn insert(&self, id: DocId, embedding: Embedding) -> Result<(), PortError> {
            self.vecs.lock().insert(id, embedding);
            Ok(())
        }
        async fn search(
            &self,
            query: &Embedding,
            top_k: usize,
        ) -> Result<Vec<(DocId, Score)>, PortError> {
            let vecs = self.vecs.lock();
            let mut scored: Vec<(DocId, Score)> = vecs
                .iter()
                .map(|(id, e)| (*id, Score(e.cosine(query))))
                .collect();
            scored.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            scored.truncate(top_k);
            Ok(scored)
        }
        async fn len(&self) -> Result<u64, PortError> {
            Ok(self.vecs.lock().len() as u64)
        }
    }

    #[derive(Default)]
    struct NullSink;
    #[async_trait]
    impl EventSink for NullSink {
        async fn publish(&self, _event: SearchEvent) {}
    }
    impl SearchEventStream for NullSink {
        fn subscribe(&self) -> BoxStream<'static, SearchEvent> {
            Box::pin(futures::stream::empty())
        }
    }

    fn engine() -> SearchEngine<ManualClock> {
        let limiter = RateLimiter::new(1_000.0, 1_000.0, Arc::new(ManualClock::new()));
        SearchEngine::new(
            Arc::new(MemStore::default()),
            Arc::new(MemLexical::default()),
            Arc::new(MemVector::default()),
            Arc::new(NullSink),
            limiter,
            SearchConfig::default(),
        )
    }

    fn doc(id: u64, title: &str, body: &str, emb: Option<Vec<f32>>) -> Document {
        Document::new(
            DocId(id),
            format!("ext-{id}"),
            title,
            body,
            emb.map(|v| Embedding::new(v).unwrap()),
        )
        .unwrap()
    }

    #[tokio::test]
    async fn indexes_and_searches_lexically() {
        let e = engine();
        e.index_document(doc(1, "Rust search", "fast inverted index", None))
            .await
            .unwrap();
        e.index_document(doc(2, "Python", "slow scripting", None))
            .await
            .unwrap();
        let q = SearchQuery::new("rust index", None, SearchMode::Lexical, 5);
        let r = e.search(&q).await.unwrap();
        assert_eq!(r.hits[0].doc_id, DocId(1));
        assert!(r.hits[0].lexical_score.is_some());
    }

    #[tokio::test]
    async fn hybrid_fuses_both_arms() {
        let e = engine();
        e.index_document(doc(1, "alpha", "beta", Some(vec![1.0, 0.0])))
            .await
            .unwrap();
        e.index_document(doc(2, "gamma", "delta", Some(vec![0.0, 1.0])))
            .await
            .unwrap();
        let q = SearchQuery::new(
            "alpha",
            Some(Embedding::new(vec![0.0, 1.0]).unwrap()),
            SearchMode::Hybrid,
            5,
        );
        let r = e.search(&q).await.unwrap();
        assert_eq!(r.mode, SearchMode::Hybrid);
        // Both documents surface via the union of lexical + vector arms.
        assert_eq!(r.hits.len(), 2);
    }

    #[tokio::test]
    async fn vector_only_ignores_text() {
        let e = engine();
        e.index_document(doc(1, "alpha", "beta", Some(vec![1.0, 0.0])))
            .await
            .unwrap();
        let q = SearchQuery::new(
            "",
            Some(Embedding::new(vec![1.0, 0.0]).unwrap()),
            SearchMode::Vector,
            5,
        );
        let r = e.search(&q).await.unwrap();
        assert_eq!(r.hits[0].doc_id, DocId(1));
        assert!(r.hits[0].vector_score.is_some());
    }

    #[tokio::test]
    async fn throttles_when_rate_exceeded() {
        let limiter = RateLimiter::new(1.0, 0.0, Arc::new(ManualClock::new()));
        let e = SearchEngine::new(
            Arc::new(MemStore::default()),
            Arc::new(MemLexical::default()),
            Arc::new(MemVector::default()),
            Arc::new(NullSink),
            limiter,
            SearchConfig::default(),
        );
        e.index_document(doc(1, "a", "b", None)).await.unwrap();
        let err = e.index_document(doc(2, "c", "d", None)).await.unwrap_err();
        assert!(matches!(err, CoreError::Throttled));
        assert_eq!(err.code(), "throttled");
    }

    #[tokio::test]
    async fn empty_query_returns_no_hits() {
        let e = engine();
        e.index_document(doc(1, "a", "b", None)).await.unwrap();
        let q = SearchQuery::new("", None, SearchMode::Lexical, 5);
        let r = e.search(&q).await.unwrap();
        assert!(r.is_empty());
    }

    #[tokio::test]
    async fn stats_report_counts() {
        let e = engine();
        e.index_document(doc(1, "a", "b", Some(vec![1.0])))
            .await
            .unwrap();
        let s = e.stats().await.unwrap();
        assert_eq!(s.documents, 1);
        assert_eq!(s.vectors, 1);
    }
}
