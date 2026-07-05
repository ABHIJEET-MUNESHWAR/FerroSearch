//! Engine configuration.

use crate::bm25::Bm25Params;
use crate::fusion::DEFAULT_RRF_K;

/// Tunable configuration for the [`crate::SearchEngine`].
#[derive(Debug, Clone, Copy)]
pub struct SearchConfig {
    /// BM25 scoring parameters.
    pub bm25: Bm25Params,
    /// RRF damping constant for hybrid fusion.
    pub rrf_k: f32,
    /// Token-bucket capacity for the ingest limiter (burst size).
    pub ingest_capacity: f64,
    /// Token-bucket refill rate for the ingest limiter (docs/sec sustained).
    pub ingest_refill_per_sec: f64,
    /// Characters of body text to include in a result snippet.
    pub snippet_len: usize,
    /// Over-fetch factor for each retrieval arm before fusion. Fetching more
    /// than `top_k` per arm improves fusion quality at low cost.
    pub candidate_multiplier: usize,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            bm25: Bm25Params::default(),
            rrf_k: DEFAULT_RRF_K,
            ingest_capacity: 4_096.0,
            ingest_refill_per_sec: 4_096.0,
            snippet_len: 160,
            candidate_multiplier: 4,
        }
    }
}

impl SearchConfig {
    /// The per-arm candidate count for a query requesting `top_k` hits.
    #[must_use]
    pub fn candidate_pool(&self, top_k: usize) -> usize {
        (top_k * self.candidate_multiplier).max(top_k)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn candidate_pool_over_fetches() {
        let c = SearchConfig::default();
        assert_eq!(c.candidate_pool(10), 40);
    }

    #[test]
    fn candidate_pool_never_below_top_k() {
        let c = SearchConfig {
            candidate_multiplier: 0,
            ..SearchConfig::default()
        };
        assert_eq!(c.candidate_pool(10), 10);
    }
}
