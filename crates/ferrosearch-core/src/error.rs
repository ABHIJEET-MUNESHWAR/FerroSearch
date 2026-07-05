//! Core error taxonomy.
//!
//! `PortError` is what adapters (stores, indexes) return across the port
//! boundary; `CoreError` is what the engine surfaces to callers. Keeping them
//! separate lets the engine classify retryable vs. terminal failures without
//! leaking adapter-specific detail.

use ferrosearch_types::InvalidDocument;
use thiserror::Error;

/// Failure returned by an adapter across a port boundary.
#[derive(Debug, Clone, Error)]
pub enum PortError {
    /// The dependency is temporarily unavailable; the call may be retried.
    #[error("dependency unavailable: {0}")]
    Unavailable(String),
    /// The dependency did not respond within its deadline.
    #[error("dependency timed out")]
    Timeout,
    /// A non-retryable internal error inside the adapter.
    #[error("internal adapter error: {0}")]
    Internal(String),
}

impl PortError {
    /// Whether a caller may sensibly retry after this error.
    #[must_use]
    pub const fn is_retryable(&self) -> bool {
        matches!(self, Self::Unavailable(_) | Self::Timeout)
    }

    /// Stable code for metrics/labels.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::Unavailable(_) => "unavailable",
            Self::Timeout => "timeout",
            Self::Internal(_) => "internal",
        }
    }
}

/// Error surfaced by the [`crate::SearchEngine`].
#[derive(Debug, Clone, Error)]
pub enum CoreError {
    /// A submitted document failed validation.
    #[error("invalid document: {0}")]
    Invalid(#[from] InvalidDocument),
    /// Ingest was rejected by the rate limiter (backpressure).
    #[error("ingest throttled: rate limit exceeded")]
    Throttled,
    /// An underlying adapter failed.
    #[error("port failure: {0}")]
    Port(#[from] PortError),
}

impl CoreError {
    /// Stable code for metrics/labels/API responses.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::Invalid(e) => e.code(),
            Self::Throttled => "throttled",
            Self::Port(e) => e.code(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn port_error_retryability() {
        assert!(PortError::Timeout.is_retryable());
        assert!(PortError::Unavailable("x".into()).is_retryable());
        assert!(!PortError::Internal("x".into()).is_retryable());
    }

    #[test]
    fn core_error_codes() {
        assert_eq!(CoreError::Throttled.code(), "throttled");
        assert_eq!(
            CoreError::from(InvalidDocument::EmptyText).code(),
            "empty_text"
        );
        assert_eq!(CoreError::from(PortError::Timeout).code(), "timeout");
    }
}
