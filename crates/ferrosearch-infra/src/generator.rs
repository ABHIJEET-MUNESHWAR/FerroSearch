//! A deterministic synthetic corpus generator for demos and benchmarks.
//!
//! It produces documents with reproducible text and embeddings (no `rand`
//! dependency; all randomness is a hashed function of the document index), so
//! demo output and benchmark inputs are byte-stable across runs.

use ferrosearch_types::{DocId, Document, Embedding};

/// Generates a reproducible corpus.
pub struct CorpusGenerator {
    dim: usize,
    vocab: Vec<&'static str>,
}

impl Default for CorpusGenerator {
    fn default() -> Self {
        Self::new(16)
    }
}

impl CorpusGenerator {
    /// Creates a generator producing `dim`-dimensional embeddings.
    #[must_use]
    pub fn new(dim: usize) -> Self {
        Self {
            dim: dim.max(1),
            vocab: vec![
                "rust",
                "search",
                "index",
                "vector",
                "lexical",
                "ranking",
                "hnsw",
                "bm25",
                "retrieval",
                "embedding",
                "query",
                "relevance",
                "corpus",
                "token",
                "hybrid",
                "fusion",
                "latency",
                "throughput",
                "graph",
                "cosine",
                "dense",
                "sparse",
                "posting",
                "document",
                "engine",
                "score",
                "recall",
                "precision",
                "semantic",
                "keyword",
            ],
        }
    }

    /// A 64-bit hash of `x` (splitmix64 finalizer) — deterministic pseudo-noise.
    fn mix(x: u64) -> u64 {
        let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Builds document `i` with `words` terms drawn deterministically.
    #[must_use]
    pub fn document(&self, i: u64, words: usize) -> Document {
        let mut title_terms = Vec::new();
        let mut body_terms = Vec::new();
        for w in 0..words.max(3) {
            let h = Self::mix(i.wrapping_mul(131) + w as u64);
            let term = self.vocab[(h as usize) % self.vocab.len()];
            if w < 3 {
                title_terms.push(term);
            } else {
                body_terms.push(term);
            }
        }
        let embedding = self.embedding(i);
        Document::new(
            DocId(i),
            format!("https://corpus.local/doc/{i}"),
            title_terms.join(" "),
            body_terms.join(" "),
            Some(embedding),
        )
        .expect("generated document is always valid")
    }

    /// A deterministic unit-ish embedding for document `i`.
    #[must_use]
    pub fn embedding(&self, i: u64) -> Embedding {
        let mut v = Vec::with_capacity(self.dim);
        for d in 0..self.dim {
            let h = Self::mix(i.wrapping_mul(1000003) + d as u64);
            // Map to [-1, 1].
            let f = (h >> 11) as f32 / (1u64 << 53) as f32;
            v.push(f * 2.0 - 1.0);
        }
        Embedding::new(v).expect("dim >= 1 guarantees non-empty")
    }

    /// Generates a corpus of `n` documents.
    #[must_use]
    pub fn corpus(&self, n: u64, words: usize) -> Vec<Document> {
        (0..n).map(|i| self.document(i, words)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_deterministic() {
        let g = CorpusGenerator::new(8);
        let a = g.document(42, 12);
        let b = g.document(42, 12);
        assert_eq!(a, b);
    }

    #[test]
    fn distinct_docs_differ() {
        let g = CorpusGenerator::new(8);
        assert_ne!(g.document(1, 10), g.document(2, 10));
    }

    #[test]
    fn embedding_has_requested_dim() {
        let g = CorpusGenerator::new(24);
        assert_eq!(g.embedding(7).dim(), 24);
    }

    #[test]
    fn corpus_has_requested_size() {
        let g = CorpusGenerator::default();
        assert_eq!(g.corpus(100, 20).len(), 100);
    }
}
