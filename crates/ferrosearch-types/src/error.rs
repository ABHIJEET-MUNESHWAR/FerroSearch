//! Validation errors for constructing domain types.

use thiserror::Error;

/// Reasons a [`crate::Document`] cannot be constructed.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum InvalidDocument {
    /// The external id was empty.
    #[error("external id must not be empty")]
    EmptyExternalId,
    /// Both the title and body were empty; there is nothing to index.
    #[error("document has no indexable text (empty title and body)")]
    EmptyText,
    /// An embedding was supplied but had zero dimensions.
    #[error("embedding must have a non-zero dimension")]
    EmptyEmbedding,
}

impl InvalidDocument {
    /// Stable, machine-readable code for logs, metrics, and API responses.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::EmptyExternalId => "empty_external_id",
            Self::EmptyText => "empty_text",
            Self::EmptyEmbedding => "empty_embedding",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_are_stable() {
        assert_eq!(InvalidDocument::EmptyExternalId.code(), "empty_external_id");
        assert_eq!(InvalidDocument::EmptyText.code(), "empty_text");
        assert_eq!(InvalidDocument::EmptyEmbedding.code(), "empty_embedding");
    }

    #[test]
    fn display_is_human_readable() {
        assert!(InvalidDocument::EmptyText
            .to_string()
            .contains("no indexable"));
    }
}
