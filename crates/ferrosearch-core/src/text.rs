//! Text analysis: a small, allocation-conscious tokenizer/analyzer.
//!
//! The analyzer lower-cases, splits on non-alphanumeric boundaries, drops a
//! curated stop-word set, and enforces a minimum token length. It is pure and
//! deterministic so both indexing and querying share identical term surfaces.

/// Minimum retained token length (single characters are dropped).
pub const MIN_TOKEN_LEN: usize = 2;

/// A compact English stop-word list. Kept small deliberately: over-aggressive
/// stop-wording hurts recall on short web/document queries.
const STOP_WORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if", "in", "into", "is", "it",
    "no", "not", "of", "on", "or", "such", "that", "the", "their", "then", "there", "these",
    "they", "this", "to", "was", "will", "with",
];

fn is_stop_word(token: &str) -> bool {
    STOP_WORDS.binary_search(&token).is_ok()
}

/// Tokenizes `text` into normalized terms.
///
/// Time complexity is `O(n)` in the number of input bytes.
#[must_use]
pub fn tokenize(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in text.split(|c: char| !c.is_alphanumeric()) {
        if raw.is_empty() {
            continue;
        }
        let lower = raw.to_lowercase();
        if lower.chars().count() < MIN_TOKEN_LEN {
            continue;
        }
        if is_stop_word(&lower) {
            continue;
        }
        out.push(lower);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_words_are_sorted_for_binary_search() {
        let mut sorted = STOP_WORDS.to_vec();
        sorted.sort_unstable();
        assert_eq!(sorted, STOP_WORDS, "STOP_WORDS must stay sorted");
    }

    #[test]
    fn lowercases_and_splits() {
        assert_eq!(tokenize("Rust-Lang Is FAST"), vec!["rust", "lang", "fast"]);
    }

    #[test]
    fn drops_stop_words_and_short_tokens() {
        // "is" is a stop word, "a" is short + stop word, "in" is a stop word.
        assert_eq!(tokenize("a search in the index"), vec!["search", "index"]);
    }

    #[test]
    fn handles_punctuation_and_numbers() {
        assert_eq!(tokenize("HNSW, BM25! v2"), vec!["hnsw", "bm25", "v2"]);
    }

    #[test]
    fn empty_input_yields_no_tokens() {
        assert!(tokenize("   ,.! ").is_empty());
    }
}
