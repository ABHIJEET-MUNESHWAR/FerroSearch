//! Query inputs and search result shapes.

use serde::{Deserialize, Serialize};

use crate::document::Embedding;
use crate::ids::{DocId, ExternalId, Score};

/// Which retrieval strategy to run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchMode {
    /// Lexical BM25 over the inverted index only.
    Lexical,
    /// Dense vector ANN over the HNSW index only.
    Vector,
    /// Both, fused with Reciprocal Rank Fusion.
    Hybrid,
}

impl SearchMode {
    /// Stable name for metrics/labels.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Lexical => "lexical",
            Self::Vector => "vector",
            Self::Hybrid => "hybrid",
        }
    }
}

impl Default for SearchMode {
    fn default() -> Self {
        Self::Hybrid
    }
}

/// A search request. `top_k` is clamped to `[1, MAX_TOP_K]` on construction so
/// downstream heaps and result vectors are always bounded.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchQuery {
    /// Free-text query (used by the lexical path).
    pub text: String,
    /// Optional query embedding (used by the vector path).
    pub embedding: Option<Embedding>,
    /// Retrieval strategy.
    pub mode: SearchMode,
    /// Number of hits to return.
    pub top_k: usize,
}

impl SearchQuery {
    /// The largest `top_k` a single query may request.
    pub const MAX_TOP_K: usize = 1_000;

    /// Builds a query, clamping `top_k` into `[1, MAX_TOP_K]`.
    #[must_use]
    pub fn new(
        text: impl Into<String>,
        embedding: Option<Embedding>,
        mode: SearchMode,
        top_k: usize,
    ) -> Self {
        Self {
            text: text.into(),
            embedding,
            mode,
            top_k: top_k.clamp(1, Self::MAX_TOP_K),
        }
    }
}

/// A single ranked result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchHit {
    /// Internal id.
    pub doc_id: DocId,
    /// External id (URL / key) for citation and dedup.
    pub external_id: ExternalId,
    /// Document title.
    pub title: String,
    /// Display snippet.
    pub snippet: String,
    /// Final fused (or single-path) score.
    pub score: Score,
    /// Lexical component (BM25), if the lexical path contributed.
    pub lexical_score: Option<Score>,
    /// Vector component (cosine), if the vector path contributed.
    pub vector_score: Option<Score>,
}

/// A full result set with lightweight timing/observability metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchResults {
    /// Ranked hits, highest score first.
    pub hits: Vec<SearchHit>,
    /// How many candidate documents were scored before top-k truncation.
    pub candidates_scored: usize,
    /// Server-side latency in microseconds.
    pub elapsed_micros: u64,
    /// The mode that produced these results.
    pub mode: SearchMode,
}

impl SearchResults {
    /// Convenience: number of hits returned.
    #[must_use]
    pub fn len(&self) -> usize {
        self.hits.len()
    }

    /// Whether the result set is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.hits.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_k_is_clamped() {
        assert_eq!(SearchQuery::new("a", None, SearchMode::Lexical, 0).top_k, 1);
        assert_eq!(
            SearchQuery::new("a", None, SearchMode::Lexical, 10_000).top_k,
            SearchQuery::MAX_TOP_K
        );
        assert_eq!(
            SearchQuery::new("a", None, SearchMode::Lexical, 25).top_k,
            25
        );
    }

    #[test]
    fn default_mode_is_hybrid() {
        assert_eq!(SearchMode::default(), SearchMode::Hybrid);
    }

    #[test]
    fn mode_names() {
        assert_eq!(SearchMode::Lexical.name(), "lexical");
        assert_eq!(SearchMode::Vector.name(), "vector");
        assert_eq!(SearchMode::Hybrid.name(), "hybrid");
    }

    #[test]
    fn results_len_and_empty() {
        let r = SearchResults {
            hits: vec![],
            candidates_scored: 0,
            elapsed_micros: 12,
            mode: SearchMode::Hybrid,
        };
        assert!(r.is_empty());
        assert_eq!(r.len(), 0);
    }
}
