//! Wiring and HTTP server assembly.

use std::sync::Arc;

use anyhow::Context as _;
use async_graphql::http::{playground_source, GraphQLPlaygroundConfig};
use async_graphql_axum::{GraphQLRequest, GraphQLResponse, GraphQLSubscription};
use axum::{
    extract::State,
    response::{Html, IntoResponse},
    routing::get,
    Router,
};
use metrics_exporter_prometheus::PrometheusHandle;

use ferrosearch_api::{build_schema, ApiContext, FerroSchema};
use ferrosearch_core::{SearchConfig, SearchEngine};
use ferrosearch_infra::{
    BroadcastEventSink, CorpusGenerator, HnswIndex, InMemoryDocumentStore, InvertedIndex,
};
use ferrosearch_resilience::{system_rate_limiter, SystemClock};

use crate::config::ServeArgs;

/// Shared HTTP state.
#[derive(Clone)]
pub struct AppState {
    /// The GraphQL schema.
    pub schema: FerroSchema,
    /// Prometheus scrape handle.
    pub metrics: PrometheusHandle,
}

/// Builds a fully wired engine plus its broadcast event bus.
#[must_use]
pub fn build_engine(
    rate_capacity: f64,
    rate_refill: f64,
) -> (SearchEngine<SystemClock>, Arc<BroadcastEventSink>) {
    let store = Arc::new(InMemoryDocumentStore::new());
    let lexical = Arc::new(InvertedIndex::default());
    let vector = Arc::new(HnswIndex::default());
    let events = Arc::new(BroadcastEventSink::default());
    let limiter = system_rate_limiter(rate_capacity, rate_refill);
    let engine = SearchEngine::new(
        store,
        lexical,
        vector,
        events.clone(),
        limiter,
        SearchConfig::default(),
    );
    (engine, events)
}

/// Optionally seeds a synthetic corpus into the engine.
///
/// # Errors
/// Propagates any indexing error.
pub async fn seed_corpus(
    engine: &SearchEngine<SystemClock>,
    docs: u64,
    dim: usize,
    words: usize,
) -> anyhow::Result<usize> {
    if docs == 0 {
        return Ok(0);
    }
    let generator = CorpusGenerator::new(dim);
    let corpus = generator.corpus(docs, words);
    let n = engine
        .index_batch(corpus)
        .await
        .context("seeding synthetic corpus")?;
    Ok(n)
}

/// Assembles the axum router from a schema and metrics handle.
pub fn build_app(schema: FerroSchema, metrics: PrometheusHandle) -> Router {
    let state = AppState { schema, metrics };
    Router::new()
        .route("/graphql", get(playground).post(graphql_handler))
        .route_service(
            "/graphql/ws",
            GraphQLSubscription::new(state.schema.clone()),
        )
        .route("/health/live", get(live))
        .route("/health/ready", get(ready))
        .route("/metrics", get(metrics_handler))
        .with_state(state)
}

async fn graphql_handler(State(state): State<AppState>, req: GraphQLRequest) -> GraphQLResponse {
    state.schema.execute(req.into_inner()).await.into()
}

async fn playground() -> impl IntoResponse {
    Html(playground_source(
        GraphQLPlaygroundConfig::new("/graphql").subscription_endpoint("/graphql/ws"),
    ))
}

async fn live() -> impl IntoResponse {
    "OK"
}

async fn ready() -> impl IntoResponse {
    "READY"
}

async fn metrics_handler(State(state): State<AppState>) -> impl IntoResponse {
    state.metrics.render()
}

/// Runs the HTTP server until a shutdown signal is received.
///
/// # Errors
/// Returns an error if binding or serving fails.
pub async fn run_server(
    args: &ServeArgs,
    schema: FerroSchema,
    metrics: PrometheusHandle,
) -> anyhow::Result<()> {
    let app = build_app(schema, metrics);
    let listener = tokio::net::TcpListener::bind(&args.bind)
        .await
        .with_context(|| format!("binding {}", args.bind))?;
    tracing::info!(bind = %args.bind, "ferrosearch listening");
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .context("server error")?;
    Ok(())
}

/// Builds the API context and schema for the given engine/events.
#[must_use]
pub fn build_schema_for(
    engine: SearchEngine<SystemClock>,
    events: Arc<BroadcastEventSink>,
    start_id: u64,
) -> FerroSchema {
    let ctx = ApiContext::new(engine, events, start_id);
    build_schema(ctx)
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => {},
        () = terminate => {},
    }
    tracing::info!("shutdown signal received");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::telemetry::test_metrics_handle;

    #[tokio::test]
    async fn engine_builds_and_seeds() {
        let (engine, _events) = build_engine(10_000.0, 10_000.0);
        let n = seed_corpus(&engine, 50, 16, 20).await.unwrap();
        assert_eq!(n, 50);
        let stats = engine.stats().await.unwrap();
        assert_eq!(stats.documents, 50);
        assert_eq!(stats.vectors, 50);
    }

    #[tokio::test]
    async fn app_assembles() {
        let (engine, events) = build_engine(10_000.0, 10_000.0);
        let schema = build_schema_for(engine, events, 0);
        let _app = build_app(schema, test_metrics_handle());
    }
}
