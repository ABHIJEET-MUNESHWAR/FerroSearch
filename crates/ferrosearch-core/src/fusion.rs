//! Reciprocal Rank Fusion (RRF) for combining ranked candidate lists.
//!
//! RRF fuses `m` ranked lists without needing calibrated scores: a document at
//! zero-based rank `r` in a list contributes `1 / (k + r + 1)` to its fused
//! score. It is robust to the very different score scales of BM25 (unbounded)
//! and cosine similarity (`[-1, 1]`), which is exactly why hybrid search
//! systems prefer it over naive score addition.

use ferrosearch_types::{DocId, Score};

/// The default RRF constant. `60` is the value from the original Cormack et al.
/// paper and is a strong general-purpose default.
pub const DEFAULT_RRF_K: f32 = 60.0;

/// Fuses several ranked lists into one, sorted by descending fused score.
///
/// Each input list is assumed to already be ordered best-first. `k` dampens the
/// contribution of lower ranks. Time complexity is `O(total_items + u log u)`
/// where `u` is the number of unique documents.
#[must_use]
pub fn reciprocal_rank_fusion(lists: &[Vec<(DocId, Score)>], k: f32) -> Vec<(DocId, Score)> {
    use std::collections::HashMap;

    let mut fused: HashMap<DocId, f32> = HashMap::new();
    for list in lists {
        for (rank, (doc_id, _score)) in list.iter().enumerate() {
            let contribution = 1.0 / (k + rank as f32 + 1.0);
            *fused.entry(*doc_id).or_insert(0.0) += contribution;
        }
    }

    let mut out: Vec<(DocId, Score)> = fused
        .into_iter()
        .map(|(doc_id, s)| (doc_id, Score(s)))
        .collect();
    // Sort by score descending, breaking ties by DocId for determinism.
    out.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn list(ids: &[u64]) -> Vec<(DocId, Score)> {
        ids.iter()
            .enumerate()
            .map(|(i, id)| (DocId(*id), Score(1.0 / (i as f32 + 1.0))))
            .collect()
    }

    #[test]
    fn agreement_ranks_first() {
        // Doc 1 is top in both lists -> should win.
        let a = list(&[1, 2, 3]);
        let b = list(&[1, 3, 2]);
        let fused = reciprocal_rank_fusion(&[a, b], DEFAULT_RRF_K);
        assert_eq!(fused[0].0, DocId(1));
    }

    #[test]
    fn union_of_documents_is_preserved() {
        let a = list(&[1, 2]);
        let b = list(&[3, 4]);
        let fused = reciprocal_rank_fusion(&[a, b], DEFAULT_RRF_K);
        assert_eq!(fused.len(), 4);
    }

    #[test]
    fn deterministic_tie_break_by_doc_id() {
        // Two docs each appearing once at rank 0 in separate lists -> equal RRF.
        let a = list(&[5]);
        let b = list(&[2]);
        let fused = reciprocal_rank_fusion(&[a, b], DEFAULT_RRF_K);
        assert_eq!(fused[0].0, DocId(2));
        assert_eq!(fused[1].0, DocId(5));
    }

    #[test]
    fn empty_input_is_empty() {
        assert!(reciprocal_rank_fusion(&[], DEFAULT_RRF_K).is_empty());
    }
}
