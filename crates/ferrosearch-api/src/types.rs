//! GraphQL anti-corruption DTOs mapping domain types to the API surface.

use async_graphql::{Enum, InputObject, SimpleObject};

use ferrosearch_core::{engine::EngineStats, LexicalStats};
use ferrosearch_types::{SearchHit, SearchMode as DomainMode, SearchResults};

/// Retrieval strategy selectable by clients.
#[derive(Enum, Copy, Clone, Eq, PartialEq, Debug)]
pub enum SearchMode {
    /// BM25 lexical only.
    Lexical,
    /// Dense-vector ANN only.
    Vector,
    /// Fused lexical + vector.
    Hybrid,
}

impl From<SearchMode> for DomainMode {
    fn from(m: SearchMode) -> Self {
        match m {
            SearchMode::Lexical => DomainMode::Lexical,
            SearchMode::Vector => DomainMode::Vector,
            SearchMode::Hybrid => DomainMode::Hybrid,
        }
    }
}

impl From<DomainMode> for SearchMode {
    fn from(m: DomainMode) -> Self {
        match m {
            DomainMode::Lexical => SearchMode::Lexical,
            DomainMode::Vector => SearchMode::Vector,
            DomainMode::Hybrid => SearchMode::Hybrid,
        }
    }
}

/// A document to index.
#[derive(InputObject)]
pub struct DocumentInput {
    /// Caller-facing external id (URL, key, ...).
    pub external_id: String,
    /// Title / heading.
    pub title: String,
    /// Body text.
    pub body: String,
    /// Optional dense embedding.
    pub embedding: Option<Vec<f32>>,
}

/// A single ranked hit.
#[derive(SimpleObject)]
pub struct SearchHitObject {
    /// Internal document id.
    pub doc_id: u64,
    /// External id (for citation / dedup).
    pub external_id: String,
    /// Title.
    pub title: String,
    /// Display snippet.
    pub snippet: String,
    /// Final (fused or single-arm) score.
    pub score: f64,
    /// BM25 component, if present.
    pub lexical_score: Option<f64>,
    /// Cosine component, if present.
    pub vector_score: Option<f64>,
}

impl From<SearchHit> for SearchHitObject {
    fn from(h: SearchHit) -> Self {
        Self {
            doc_id: h.doc_id.value(),
            external_id: h.external_id.0,
            title: h.title,
            snippet: h.snippet,
            score: f64::from(h.score.value()),
            lexical_score: h.lexical_score.map(|s| f64::from(s.value())),
            vector_score: h.vector_score.map(|s| f64::from(s.value())),
        }
    }
}

/// A full result set.
#[derive(SimpleObject)]
pub struct SearchResultsObject {
    /// Ranked hits.
    pub hits: Vec<SearchHitObject>,
    /// Candidates scored before truncation.
    pub candidates_scored: u64,
    /// Server-side latency (microseconds).
    pub elapsed_micros: u64,
    /// Mode used.
    pub mode: SearchMode,
}

impl From<SearchResults> for SearchResultsObject {
    fn from(r: SearchResults) -> Self {
        Self {
            hits: r.hits.into_iter().map(Into::into).collect(),
            candidates_scored: r.candidates_scored as u64,
            elapsed_micros: r.elapsed_micros,
            mode: r.mode.into(),
        }
    }
}

/// Lexical index statistics.
#[derive(SimpleObject)]
pub struct LexicalStatsObject {
    /// Indexed documents.
    pub doc_count: u64,
    /// Distinct terms.
    pub term_count: u64,
    /// Average document length in tokens.
    pub avg_doc_len: f64,
}

impl From<LexicalStats> for LexicalStatsObject {
    fn from(s: LexicalStats) -> Self {
        Self {
            doc_count: s.doc_count,
            term_count: s.term_count,
            avg_doc_len: f64::from(s.avg_doc_len),
        }
    }
}

/// Aggregate engine statistics.
#[derive(SimpleObject)]
pub struct EngineStatsObject {
    /// Stored documents.
    pub documents: u64,
    /// Vectors in the ANN index.
    pub vectors: u64,
    /// Lexical statistics.
    pub lexical: LexicalStatsObject,
}

impl From<EngineStats> for EngineStatsObject {
    fn from(s: EngineStats) -> Self {
        Self {
            documents: s.documents,
            vectors: s.vectors,
            lexical: s.lexical.into(),
        }
    }
}
