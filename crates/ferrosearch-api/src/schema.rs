//! Query, Mutation, and Subscription roots.

use std::sync::atomic::Ordering;

use async_graphql::{Context, Object, Result, Subscription};
use futures::Stream;
use futures::StreamExt;

use ferrosearch_types::{DocId, Document, Embedding, SearchQuery};

use crate::types::{DocumentInput, EngineStatsObject, SearchMode, SearchResultsObject};
use crate::ApiContext;

fn to_err(e: impl std::fmt::Display) -> async_graphql::Error {
    async_graphql::Error::new(e.to_string())
}

fn ctx(context: &Context<'_>) -> Result<ApiContext> {
    Ok(context.data::<ApiContext>()?.clone())
}

fn parse_embedding(values: Option<Vec<f32>>) -> Result<Option<Embedding>> {
    match values {
        Some(v) if !v.is_empty() => Ok(Some(Embedding::new(v).map_err(to_err)?)),
        _ => Ok(None),
    }
}

/// Read-side queries.
pub struct QueryRoot;

#[Object]
impl QueryRoot {
    /// API semantic version.
    async fn api_version(&self) -> &'static str {
        env!("CARGO_PKG_VERSION")
    }

    /// Runs a hybrid (or single-arm) search.
    async fn search(
        &self,
        context: &Context<'_>,
        text: String,
        #[graphql(default_with = "SearchMode::Hybrid")] mode: SearchMode,
        #[graphql(default = 10)] top_k: i32,
        embedding: Option<Vec<f32>>,
    ) -> Result<SearchResultsObject> {
        let c = ctx(context)?;
        let embedding = parse_embedding(embedding)?;
        let top_k = usize::try_from(top_k.max(1)).unwrap_or(10);
        let query = SearchQuery::new(text, embedding, mode.into(), top_k);
        let results = c.engine.search(&query).await.map_err(to_err)?;
        Ok(results.into())
    }

    /// Aggregate index statistics.
    async fn stats(&self, context: &Context<'_>) -> Result<EngineStatsObject> {
        let c = ctx(context)?;
        Ok(c.engine.stats().await.map_err(to_err)?.into())
    }
}

/// Write-side mutations.
pub struct MutationRoot;

#[Object]
impl MutationRoot {
    /// Indexes a single document, returning the assigned internal id.
    async fn index_document(&self, context: &Context<'_>, input: DocumentInput) -> Result<u64> {
        let c = ctx(context)?;
        let id = c.next_id.fetch_add(1, Ordering::SeqCst);
        let embedding = parse_embedding(input.embedding)?;
        let doc = Document::new(
            DocId(id),
            input.external_id,
            input.title,
            input.body,
            embedding,
        )
        .map_err(to_err)?;
        c.engine.index_document(doc).await.map_err(to_err)?;
        Ok(id)
    }

    /// Indexes a batch of documents, returning the count indexed.
    async fn index_documents(
        &self,
        context: &Context<'_>,
        inputs: Vec<DocumentInput>,
    ) -> Result<u64> {
        let c = ctx(context)?;
        let mut docs = Vec::with_capacity(inputs.len());
        for input in inputs {
            let id = c.next_id.fetch_add(1, Ordering::SeqCst);
            let embedding = parse_embedding(input.embedding)?;
            docs.push(
                Document::new(
                    DocId(id),
                    input.external_id,
                    input.title,
                    input.body,
                    embedding,
                )
                .map_err(to_err)?,
            );
        }
        let n = c.engine.index_batch(docs).await.map_err(to_err)?;
        Ok(n as u64)
    }
}

/// Live event subscriptions (read side of CQRS).
pub struct SubscriptionRoot;

#[Subscription]
impl SubscriptionRoot {
    /// Streams `document_indexed` / `query_served` events as they occur.
    async fn search_events(
        &self,
        context: &Context<'_>,
    ) -> Result<impl Stream<Item = SearchEventView>> {
        let c = ctx(context)?;
        Ok(c.events.subscribe().map(SearchEventView::from))
    }
}

/// A flattened GraphQL view of a domain event.
#[derive(async_graphql::SimpleObject)]
pub struct SearchEventView {
    /// Event kind: `document_indexed` or `query_served`.
    pub kind: String,
    /// Doc id (for `document_indexed`).
    pub doc_id: Option<u64>,
    /// Whether the doc was vectorized (for `document_indexed`).
    pub vectorized: Option<bool>,
    /// Retrieval mode (for `query_served`).
    pub mode: Option<SearchMode>,
    /// Hit count (for `query_served`).
    pub hits: Option<u64>,
    /// Latency micros (for `query_served`).
    pub elapsed_micros: Option<u64>,
}

impl From<ferrosearch_core::SearchEvent> for SearchEventView {
    fn from(e: ferrosearch_core::SearchEvent) -> Self {
        use ferrosearch_core::SearchEvent as E;
        match e {
            E::DocumentIndexed {
                doc_id, vectorized, ..
            } => Self {
                kind: "document_indexed".into(),
                doc_id: Some(doc_id.value()),
                vectorized: Some(vectorized),
                mode: None,
                hits: None,
                elapsed_micros: None,
            },
            E::QueryServed {
                mode,
                hits,
                elapsed_micros,
                ..
            } => Self {
                kind: "query_served".into(),
                doc_id: None,
                vectorized: None,
                mode: Some(mode.into()),
                hits: Some(hits as u64),
                elapsed_micros: Some(elapsed_micros),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use async_graphql::{Request, Value};
    use ferrosearch_core::{SearchConfig, SearchEngine};
    use ferrosearch_infra::{BroadcastEventSink, HnswIndex, InMemoryDocumentStore, InvertedIndex};
    use ferrosearch_resilience::{RateLimiter, SystemClock};

    use crate::{build_query_schema, ApiContext};

    fn schema() -> async_graphql::Schema<
        super::QueryRoot,
        super::MutationRoot,
        async_graphql::EmptySubscription,
    > {
        let store = Arc::new(InMemoryDocumentStore::new());
        let lexical = Arc::new(InvertedIndex::default());
        let vector = Arc::new(HnswIndex::default());
        let events = Arc::new(BroadcastEventSink::default());
        let limiter = RateLimiter::new(10_000.0, 10_000.0, Arc::new(SystemClock::new()));
        let engine = SearchEngine::new(
            store,
            lexical,
            vector,
            events.clone(),
            limiter,
            SearchConfig::default(),
        );
        let ctx = ApiContext::new(engine, events, 0);
        build_query_schema(ctx)
    }

    #[tokio::test]
    async fn api_version_resolves() {
        let r = schema().execute("{ apiVersion }").await;
        assert!(r.errors.is_empty());
    }

    #[tokio::test]
    async fn index_then_search() {
        let s = schema();
        let m = r#"mutation { indexDocument(input: { externalId: "e1", title: "Rust search", body: "fast inverted index", embedding: [1.0, 0.0] }) }"#;
        let r = s.execute(Request::new(m)).await;
        assert!(r.errors.is_empty(), "{:?}", r.errors);

        let q = r#"{ search(text: "rust index", mode: LEXICAL, topK: 5) { hits { externalId score } candidatesScored mode } }"#;
        let r = s.execute(Request::new(q)).await;
        assert!(r.errors.is_empty(), "{:?}", r.errors);
        if let Value::Object(map) = r.data {
            let search = &map["search"];
            if let Value::Object(so) = search {
                if let Value::List(hits) = &so["hits"] {
                    assert_eq!(hits.len(), 1);
                }
            }
        }
    }

    #[tokio::test]
    async fn stats_query() {
        let r = schema()
            .execute("{ stats { documents vectors lexical { docCount } } }")
            .await;
        assert!(r.errors.is_empty(), "{:?}", r.errors);
    }

    #[tokio::test]
    async fn batch_index() {
        let s = schema();
        let m = r#"mutation { indexDocuments(inputs: [
            { externalId: "a", title: "one", body: "alpha", embedding: [1.0, 0.0] },
            { externalId: "b", title: "two", body: "beta", embedding: [0.0, 1.0] }
        ]) }"#;
        let r = s.execute(Request::new(m)).await;
        assert!(r.errors.is_empty(), "{:?}", r.errors);
    }
}
