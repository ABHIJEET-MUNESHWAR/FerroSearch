//! # ferrosearch-api
//!
//! The GraphQL surface for FerroSearch. GraphQL (over REST) is used because the
//! API exposes more than five related operations — indexing mutations, several
//! query shapes, and a live subscription — that benefit from a single typed
//! schema and client-driven field selection.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod schema;
mod types;

use std::sync::atomic::AtomicU64;
use std::sync::Arc;

use async_graphql::{EmptySubscription, Schema};
use ferrosearch_core::{SearchEngine, SearchEventStream};
use ferrosearch_resilience::SystemClock;

pub use schema::{MutationRoot, QueryRoot, SubscriptionRoot};
pub use types::{
    DocumentInput, EngineStatsObject, LexicalStatsObject, SearchHitObject,
    SearchMode as ApiSearchMode, SearchResultsObject,
};

/// Shared context injected into every resolver.
#[derive(Clone)]
pub struct ApiContext {
    /// The hybrid search engine.
    pub engine: SearchEngine<SystemClock>,
    /// The read-side event stream for subscriptions.
    pub events: Arc<dyn SearchEventStream>,
    /// Monotonic allocator for internal document ids.
    pub next_id: Arc<AtomicU64>,
}

impl ApiContext {
    /// Builds a new context with the id allocator starting at `start_id`.
    #[must_use]
    pub fn new(
        engine: SearchEngine<SystemClock>,
        events: Arc<dyn SearchEventStream>,
        start_id: u64,
    ) -> Self {
        Self {
            engine,
            events,
            next_id: Arc::new(AtomicU64::new(start_id)),
        }
    }
}

/// The concrete schema type.
pub type FerroSchema = Schema<QueryRoot, MutationRoot, SubscriptionRoot>;

/// Builds the GraphQL schema with depth/complexity guards (defense in depth
/// against pathological queries).
#[must_use]
pub fn build_schema(ctx: ApiContext) -> FerroSchema {
    Schema::build(QueryRoot, MutationRoot, SubscriptionRoot)
        .limit_depth(12)
        .limit_complexity(512)
        .data(ctx)
        .finish()
}

/// A schema with an empty subscription, for tests that do not exercise streams.
#[must_use]
pub fn build_query_schema(ctx: ApiContext) -> Schema<QueryRoot, MutationRoot, EmptySubscription> {
    Schema::build(QueryRoot, MutationRoot, EmptySubscription)
        .limit_depth(12)
        .limit_complexity(512)
        .data(ctx)
        .finish()
}
