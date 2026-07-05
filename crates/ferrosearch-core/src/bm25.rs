//! BM25 lexical relevance scoring (Okapi BM25).
//!
//! BM25 ranks a document `d` for a query term `t` as:
//!
//! ```text
//! idf(t)  = ln( (N - df + 0.5) / (df + 0.5) + 1 )
//! score   = idf(t) * ( tf * (k1 + 1) )
//!                  / ( tf + k1 * (1 - b + b * |d| / avgdl) )
//! ```
//!
//! where `N` is the corpus size, `df` the document frequency of `t`, `tf` the
//! term frequency in `d`, `|d|` the document length in tokens, and `avgdl` the
//! average document length. The `+ 1` inside the idf log keeps it non-negative
//! (the Lucene convention), avoiding negative contributions for very common
//! terms that would otherwise penalise documents.

/// Tunable BM25 parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bm25Params {
    /// Term-frequency saturation. Higher `k1` rewards repeated terms more.
    pub k1: f32,
    /// Length normalization strength in `[0, 1]`.
    pub b: f32,
}

impl Default for Bm25Params {
    fn default() -> Self {
        // Widely used defaults (Lucene / Elasticsearch).
        Self { k1: 1.2, b: 0.75 }
    }
}

impl Bm25Params {
    /// Inverse document frequency for a term with document frequency `df` in a
    /// corpus of `n_docs` documents.
    #[must_use]
    pub fn idf(&self, df: u64, n_docs: u64) -> f32 {
        let n = n_docs as f32;
        let df = df as f32;
        ((n - df + 0.5) / (df + 0.5) + 1.0).ln()
    }

    /// Full BM25 contribution of a single term occurrence set within one
    /// document.
    ///
    /// # Panics
    /// Never panics; `avg_doc_len` of `0.0` is treated as `1.0` to avoid a
    /// division by zero on an empty corpus.
    #[must_use]
    pub fn term_score(&self, tf: u32, df: u64, n_docs: u64, doc_len: u32, avg_doc_len: f32) -> f32 {
        if tf == 0 {
            return 0.0;
        }
        let avgdl = if avg_doc_len <= 0.0 { 1.0 } else { avg_doc_len };
        let tf = tf as f32;
        let idf = self.idf(df, n_docs);
        let norm = 1.0 - self.b + self.b * (doc_len as f32 / avgdl);
        idf * (tf * (self.k1 + 1.0)) / (tf + self.k1 * norm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idf_is_higher_for_rarer_terms() {
        let p = Bm25Params::default();
        let rare = p.idf(1, 1000);
        let common = p.idf(500, 1000);
        assert!(rare > common);
    }

    #[test]
    fn zero_tf_scores_zero() {
        let p = Bm25Params::default();
        assert_eq!(p.term_score(0, 1, 100, 10, 10.0), 0.0);
    }

    #[test]
    fn more_frequent_term_scores_higher() {
        let p = Bm25Params::default();
        let low = p.term_score(1, 5, 100, 10, 10.0);
        let high = p.term_score(5, 5, 100, 10, 10.0);
        assert!(high > low);
    }

    #[test]
    fn saturates_with_k1() {
        // With tf growing large, the score approaches idf*(k1+1); increments shrink.
        let p = Bm25Params::default();
        let s10 = p.term_score(10, 5, 100, 10, 10.0);
        let s100 = p.term_score(100, 5, 100, 10, 10.0);
        let s1000 = p.term_score(1000, 5, 100, 10, 10.0);
        assert!(s100 - s10 > s1000 - s100);
    }

    #[test]
    fn longer_document_is_penalised() {
        let p = Bm25Params::default();
        let short = p.term_score(3, 5, 100, 5, 10.0);
        let long = p.term_score(3, 5, 100, 40, 10.0);
        assert!(short > long);
    }

    #[test]
    fn empty_corpus_avgdl_does_not_panic() {
        let p = Bm25Params::default();
        let s = p.term_score(1, 1, 1, 1, 0.0);
        assert!(s.is_finite());
    }
}
