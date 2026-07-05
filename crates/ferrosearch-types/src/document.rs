//! Documents and their optional dense embeddings.

use serde::{Deserialize, Serialize};

use crate::error::InvalidDocument;
use crate::ids::{DocId, ExternalId};

/// A dense embedding vector. Construction guarantees a non-zero dimension so
/// downstream ANN math never divides by a zero-length vector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Embedding(Vec<f32>);

impl Embedding {
    /// Creates an embedding, rejecting an empty vector.
    ///
    /// # Errors
    /// Returns [`InvalidDocument::EmptyEmbedding`] if `values` is empty.
    pub fn new(values: Vec<f32>) -> Result<Self, InvalidDocument> {
        if values.is_empty() {
            return Err(InvalidDocument::EmptyEmbedding);
        }
        Ok(Self(values))
    }

    /// Number of dimensions.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.0.len()
    }

    /// Borrows the raw components.
    #[must_use]
    pub fn as_slice(&self) -> &[f32] {
        &self.0
    }

    /// L2 norm of the vector.
    #[must_use]
    pub fn norm(&self) -> f32 {
        self.0.iter().map(|x| x * x).sum::<f32>().sqrt()
    }

    /// Cosine similarity with `other`. Returns `0.0` if dimensions differ or
    /// either vector has zero magnitude (both are non-matches, not errors).
    #[must_use]
    pub fn cosine(&self, other: &Embedding) -> f32 {
        if self.0.len() != other.0.len() {
            return 0.0;
        }
        let dot: f32 = self.0.iter().zip(other.0.iter()).map(|(a, b)| a * b).sum();
        let denom = self.norm() * other.norm();
        if denom == 0.0 {
            0.0
        } else {
            dot / denom
        }
    }
}

/// An indexable document. Construction is validated: a non-empty external id and
/// at least some indexable text (title or body) are required.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Document {
    /// Internal dense id assigned by the index.
    pub id: DocId,
    /// Caller-facing external key (URL, UUID, ...).
    pub external_id: ExternalId,
    /// Short title / heading (weighted higher when scoring).
    pub title: String,
    /// Main body text.
    pub body: String,
    /// Optional dense embedding for vector retrieval.
    pub embedding: Option<Embedding>,
}

impl Document {
    /// Constructs a validated document.
    ///
    /// # Errors
    /// - [`InvalidDocument::EmptyExternalId`] if `external_id` is blank.
    /// - [`InvalidDocument::EmptyText`] if both `title` and `body` are blank.
    pub fn new(
        id: DocId,
        external_id: impl Into<String>,
        title: impl Into<String>,
        body: impl Into<String>,
        embedding: Option<Embedding>,
    ) -> Result<Self, InvalidDocument> {
        let external_id = external_id.into();
        if external_id.trim().is_empty() {
            return Err(InvalidDocument::EmptyExternalId);
        }
        let title = title.into();
        let body = body.into();
        if title.trim().is_empty() && body.trim().is_empty() {
            return Err(InvalidDocument::EmptyText);
        }
        Ok(Self {
            id,
            external_id: ExternalId(external_id),
            title,
            body,
            embedding,
        })
    }

    /// The full indexable text: title first (so title terms occur early and are
    /// naturally weighted by proximity-agnostic BM25 term frequency), then body.
    #[must_use]
    pub fn indexable_text(&self) -> String {
        if self.title.is_empty() {
            self.body.clone()
        } else if self.body.is_empty() {
            self.title.clone()
        } else {
            format!("{} {}", self.title, self.body)
        }
    }

    /// A short snippet for result display (first `max_chars` of the body).
    #[must_use]
    pub fn snippet(&self, max_chars: usize) -> String {
        let source = if self.body.is_empty() {
            &self.title
        } else {
            &self.body
        };
        if source.chars().count() <= max_chars {
            source.clone()
        } else {
            let truncated: String = source.chars().take(max_chars).collect();
            format!("{truncated}…")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_empty_external_id() {
        let err = Document::new(DocId(1), "  ", "t", "b", None).unwrap_err();
        assert_eq!(err, InvalidDocument::EmptyExternalId);
    }

    #[test]
    fn rejects_empty_text() {
        let err = Document::new(DocId(1), "ext", "", "", None).unwrap_err();
        assert_eq!(err, InvalidDocument::EmptyText);
    }

    #[test]
    fn indexable_text_combines_title_and_body() {
        let d = Document::new(DocId(1), "ext", "Rust", "is fast", None).unwrap();
        assert_eq!(d.indexable_text(), "Rust is fast");
    }

    #[test]
    fn snippet_truncates_with_ellipsis() {
        let d = Document::new(DocId(1), "ext", "T", "abcdefghij", None).unwrap();
        assert_eq!(d.snippet(5), "abcde…");
        assert_eq!(d.snippet(50), "abcdefghij");
    }

    #[test]
    fn embedding_rejects_empty() {
        assert_eq!(
            Embedding::new(vec![]).unwrap_err(),
            InvalidDocument::EmptyEmbedding
        );
    }

    #[test]
    fn cosine_of_identical_is_one() {
        let a = Embedding::new(vec![1.0, 0.0, 1.0]).unwrap();
        let b = Embedding::new(vec![1.0, 0.0, 1.0]).unwrap();
        assert!((a.cosine(&b) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn cosine_of_orthogonal_is_zero() {
        let a = Embedding::new(vec![1.0, 0.0]).unwrap();
        let b = Embedding::new(vec![0.0, 1.0]).unwrap();
        assert!(a.cosine(&b).abs() < 1e-6);
    }

    #[test]
    fn cosine_dim_mismatch_is_zero() {
        let a = Embedding::new(vec![1.0, 0.0]).unwrap();
        let b = Embedding::new(vec![1.0]).unwrap();
        assert_eq!(a.cosine(&b), 0.0);
    }
}
