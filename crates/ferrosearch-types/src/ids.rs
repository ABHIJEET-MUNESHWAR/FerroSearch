//! Strongly-typed identifiers and scores.
//!
//! Newtypes keep an internal `DocId` (a compact `u64` used by the posting lists
//! and the vector index) distinct from an `ExternalId` (the caller-facing string
//! key such as a URL or database primary key). Mixing the two is a compile error.

use std::fmt;

use serde::{Deserialize, Serialize};

/// A compact, dense, internal document identifier used by index structures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct DocId(pub u64);

impl DocId {
    /// Returns the raw numeric value.
    #[must_use]
    pub const fn value(self) -> u64 {
        self.0
    }
}

impl fmt::Display for DocId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "doc:{}", self.0)
    }
}

/// A caller-facing external identifier (URL, UUID, DB key, ...).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ExternalId(pub String);

impl ExternalId {
    /// Borrows the underlying string.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ExternalId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<&str> for ExternalId {
    fn from(s: &str) -> Self {
        Self(s.to_owned())
    }
}

/// A term identifier within the dictionary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TermId(pub u32);

impl TermId {
    /// Returns the raw numeric value.
    #[must_use]
    pub const fn value(self) -> u32 {
        self.0
    }
}

/// A relevance score. Wraps `f32` with a total order suitable for ranking
/// (NaN is treated as the smallest value so it always sinks to the bottom).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Score(pub f32);

impl Score {
    /// The zero score.
    pub const ZERO: Score = Score(0.0);

    /// Returns the raw float value.
    #[must_use]
    pub const fn value(self) -> f32 {
        self.0
    }
}

impl Eq for Score {}

impl PartialOrd for Score {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Score {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Total order: NaN sinks to the bottom so ranking never panics.
        self.0
            .partial_cmp(&other.0)
            .unwrap_or_else(|| match (self.0.is_nan(), other.0.is_nan()) {
                (true, true) => std::cmp::Ordering::Equal,
                (true, false) => std::cmp::Ordering::Less,
                (false, true) => std::cmp::Ordering::Greater,
                (false, false) => std::cmp::Ordering::Equal,
            })
    }
}

impl fmt::Display for Score {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:.4}", self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn score_orders_nan_last() {
        let mut v = [Score(1.0), Score(f32::NAN), Score(2.0), Score(0.5)];
        v.sort();
        // NaN first (smallest), then ascending finite values.
        assert!(v[0].0.is_nan());
        assert_eq!(v[1], Score(0.5));
        assert_eq!(v[3], Score(2.0));
    }

    #[test]
    fn doc_id_display_and_value() {
        let d = DocId(42);
        assert_eq!(d.value(), 42);
        assert_eq!(d.to_string(), "doc:42");
    }

    #[test]
    fn external_id_from_str() {
        let e = ExternalId::from("https://example.com/a");
        assert_eq!(e.as_str(), "https://example.com/a");
        assert_eq!(e.to_string(), "https://example.com/a");
    }

    #[test]
    fn term_id_value() {
        assert_eq!(TermId(7).value(), 7);
    }
}
