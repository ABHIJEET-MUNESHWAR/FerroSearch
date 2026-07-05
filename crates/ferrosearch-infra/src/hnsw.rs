//! An HNSW (Hierarchical Navigable Small World) approximate-nearest-neighbor
//! vector index.
//!
//! HNSW builds a layered proximity graph: upper layers are sparse "express
//! lanes" for coarse navigation, the bottom layer is dense for fine-grained
//! search. A query greedily descends from the top entry point, then runs a
//! best-first `ef`-bounded search at layer 0. This yields `O(log N)`-ish
//! expected query cost versus the `O(N)` of a brute-force scan.
//!
//! Vectors are stored L2-normalized, so the dot product equals cosine
//! similarity and the search distance is `1 - cosine` (smaller is nearer).
//!
//! Level assignment uses a deterministic xorshift PRNG (no `rand` dependency),
//! keeping builds reproducible for tests and benchmarks.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};

use async_trait::async_trait;
use parking_lot::RwLock;

use ferrosearch_core::{PortError, VectorIndex};
use ferrosearch_types::{DocId, Embedding, Score};

/// Tunable HNSW parameters.
#[derive(Debug, Clone, Copy)]
pub struct HnswConfig {
    /// Target neighbor count per node on layers `> 0`.
    pub m: usize,
    /// Candidate list size during construction (higher = better graph, slower build).
    pub ef_construction: usize,
    /// Candidate list size during search (higher = better recall, slower query).
    pub ef_search: usize,
}

impl Default for HnswConfig {
    fn default() -> Self {
        Self {
            m: 16,
            ef_construction: 200,
            ef_search: 64,
        }
    }
}

impl HnswConfig {
    fn max_m(&self, layer: usize) -> usize {
        if layer == 0 {
            self.m * 2
        } else {
            self.m
        }
    }

    fn level_mult(&self) -> f64 {
        // Standard 1 / ln(M).
        1.0 / (self.m as f64).max(2.0).ln()
    }
}

/// A total-order wrapper over `f32` distances for use in binary heaps.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Dist(f32);
impl Eq for Dist {}
impl PartialOrd for Dist {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Dist {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

struct Node {
    id: DocId,
    vector: Vec<f32>,
    /// neighbors[layer] = positions of neighbors on that layer
    neighbors: Vec<Vec<usize>>,
}

#[derive(Default)]
struct Graph {
    nodes: Vec<Node>,
    id_to_pos: HashMap<DocId, usize>,
    entry: Option<usize>,
    max_layer: usize,
    rng: u64,
}

fn normalize(v: &[f32]) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm == 0.0 {
        v.to_vec()
    } else {
        v.iter().map(|x| x / norm).collect()
    }
}

/// Distance between two normalized vectors: `1 - dot` (== `1 - cosine`).
fn distance(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 2.0; // maximally far; guards accidental dim mismatch
    }
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    1.0 - dot
}

/// The HNSW vector index adapter.
pub struct HnswIndex {
    config: HnswConfig,
    graph: RwLock<Graph>,
}

impl Default for HnswIndex {
    fn default() -> Self {
        Self::new(HnswConfig::default())
    }
}

impl HnswIndex {
    /// Creates an empty index.
    #[must_use]
    pub fn new(config: HnswConfig) -> Self {
        Self {
            config,
            graph: RwLock::new(Graph {
                rng: 0x9E37_79B9_7F4A_7C15,
                ..Graph::default()
            }),
        }
    }

    fn next_level(g: &mut Graph, mult: f64) -> usize {
        // xorshift64 -> uniform in (0, 1] -> exponential level.
        let mut x = g.rng;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        g.rng = x;
        let u = ((x >> 11) as f64 / (1u64 << 53) as f64).max(f64::MIN_POSITIVE);
        (-u.ln() * mult).floor() as usize
    }

    /// Best-first `ef`-bounded search on a single `layer`, seeded from `entry`.
    /// Returns `(distance, pos)` candidates (unsorted heap contents).
    fn search_layer(
        g: &Graph,
        query: &[f32],
        entry: usize,
        ef: usize,
        layer: usize,
    ) -> Vec<(f32, usize)> {
        let mut visited: HashSet<usize> = HashSet::new();
        visited.insert(entry);

        let d0 = distance(query, &g.nodes[entry].vector);
        // candidates: min-heap on distance (nearest popped first) via Reverse.
        let mut candidates: BinaryHeap<std::cmp::Reverse<(Dist, usize)>> = BinaryHeap::new();
        candidates.push(std::cmp::Reverse((Dist(d0), entry)));
        // results: max-heap on distance (farthest on top) so we can evict.
        let mut results: BinaryHeap<(Dist, usize)> = BinaryHeap::new();
        results.push((Dist(d0), entry));

        while let Some(std::cmp::Reverse((Dist(cd), cpos))) = candidates.pop() {
            let worst = results.peek().map(|(Dist(d), _)| *d).unwrap_or(f32::MAX);
            if cd > worst && results.len() >= ef {
                break;
            }
            for &npos in &g.nodes[cpos].neighbors[layer] {
                if !visited.insert(npos) {
                    continue;
                }
                let d = distance(query, &g.nodes[npos].vector);
                let worst = results.peek().map(|(Dist(w), _)| *w).unwrap_or(f32::MAX);
                if results.len() < ef || d < worst {
                    candidates.push(std::cmp::Reverse((Dist(d), npos)));
                    results.push((Dist(d), npos));
                    if results.len() > ef {
                        results.pop();
                    }
                }
            }
        }
        results.into_iter().map(|(Dist(d), p)| (d, p)).collect()
    }

    /// Greedy descent through the upper layers to find the entry for `target`.
    fn greedy_entry(g: &Graph, query: &[f32], from_layer: usize, to_layer: usize) -> usize {
        let mut cur = g.entry.expect("greedy_entry requires an entry point");
        let mut layer = from_layer;
        while layer > to_layer {
            let mut best = Self::search_layer(g, query, cur, 1, layer);
            best.sort_by(|a, b| a.0.total_cmp(&b.0));
            if let Some((_, pos)) = best.first() {
                cur = *pos;
            }
            layer -= 1;
        }
        cur
    }

    fn connect(g: &mut Graph, pos: usize, neighbor: usize, layer: usize, max_m: usize) {
        g.nodes[pos].neighbors[layer].push(neighbor);
        g.nodes[neighbor].neighbors[layer].push(pos);
        // Prune the neighbor's list back to max_m nearest.
        Self::prune(g, neighbor, layer, max_m);
        Self::prune(g, pos, layer, max_m);
    }

    fn prune(g: &mut Graph, pos: usize, layer: usize, max_m: usize) {
        if g.nodes[pos].neighbors[layer].len() <= max_m {
            return;
        }
        let base = g.nodes[pos].vector.clone();
        let mut scored: Vec<(f32, usize)> = g.nodes[pos].neighbors[layer]
            .iter()
            .map(|&n| (distance(&base, &g.nodes[n].vector), n))
            .collect();
        scored.sort_by(|a, b| a.0.total_cmp(&b.0));
        scored.truncate(max_m);
        g.nodes[pos].neighbors[layer] = scored.into_iter().map(|(_, n)| n).collect();
    }
}

#[async_trait]
impl VectorIndex for HnswIndex {
    async fn insert(&self, id: DocId, embedding: Embedding) -> Result<(), PortError> {
        let vector = normalize(embedding.as_slice());
        let mult = self.config.level_mult();
        let mut g = self.graph.write();

        // Upsert: overwrite the stored vector if the id already exists. (Graph
        // links are kept; the vector update still improves subsequent scoring.)
        if let Some(&pos) = g.id_to_pos.get(&id) {
            g.nodes[pos].vector = vector;
            return Ok(());
        }

        let level = Self::next_level(&mut g, mult);
        let pos = g.nodes.len();
        g.nodes.push(Node {
            id,
            vector,
            neighbors: vec![Vec::new(); level + 1],
        });
        g.id_to_pos.insert(id, pos);

        if g.entry.is_none() {
            g.entry = Some(pos);
            g.max_layer = level;
            return Ok(());
        }

        let query = g.nodes[pos].vector.clone();
        let max_layer = g.max_layer;
        let mut cur = if max_layer > level {
            Self::greedy_entry(&g, &query, max_layer, level)
        } else {
            g.entry.unwrap()
        };

        let start = level.min(max_layer);
        for layer in (0..=start).rev() {
            let mut found = Self::search_layer(&g, &query, cur, self.config.ef_construction, layer);
            found.sort_by(|a, b| a.0.total_cmp(&b.0));
            let max_m = self.config.max_m(layer);
            let selected: Vec<usize> = found
                .iter()
                .filter(|(_, p)| *p != pos)
                .take(self.config.m)
                .map(|(_, p)| *p)
                .collect();
            for n in selected {
                Self::connect(&mut g, pos, n, layer, max_m);
            }
            if let Some((_, p)) = found.first() {
                cur = *p;
            }
        }

        if level > g.max_layer {
            g.max_layer = level;
            g.entry = Some(pos);
        }
        Ok(())
    }

    async fn search(
        &self,
        query: &Embedding,
        top_k: usize,
    ) -> Result<Vec<(DocId, Score)>, PortError> {
        let g = self.graph.read();
        if g.entry.is_none() || top_k == 0 {
            return Ok(Vec::new());
        }
        let q = normalize(query.as_slice());
        let cur = Self::greedy_entry(&g, &q, g.max_layer, 0);
        let ef = self.config.ef_search.max(top_k);
        let mut found = Self::search_layer(&g, &q, cur, ef, 0);
        found.sort_by(|a, b| a.0.total_cmp(&b.0));
        found.truncate(top_k);
        Ok(found
            .into_iter()
            .map(|(d, p)| (g.nodes[p].id, Score(1.0 - d)))
            .collect())
    }

    async fn len(&self) -> Result<u64, PortError> {
        Ok(self.graph.read().nodes.len() as u64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn emb(v: Vec<f32>) -> Embedding {
        Embedding::new(v).unwrap()
    }

    #[tokio::test]
    async fn finds_nearest_on_small_set() {
        let idx = HnswIndex::default();
        idx.insert(DocId(1), emb(vec![1.0, 0.0, 0.0]))
            .await
            .unwrap();
        idx.insert(DocId(2), emb(vec![0.0, 1.0, 0.0]))
            .await
            .unwrap();
        idx.insert(DocId(3), emb(vec![0.0, 0.0, 1.0]))
            .await
            .unwrap();

        let hits = idx.search(&emb(vec![0.9, 0.1, 0.0]), 1).await.unwrap();
        assert_eq!(hits[0].0, DocId(1));
    }

    #[tokio::test]
    async fn recall_against_brute_force() {
        // Build a deterministic 200-point set; HNSW top-1 should match brute force
        // top-1 the vast majority of the time. We assert high agreement.
        let idx = HnswIndex::new(HnswConfig {
            m: 16,
            ef_construction: 200,
            ef_search: 128,
        });
        let mut raw: Vec<Vec<f32>> = Vec::new();
        for i in 0..200u64 {
            let a = (i as f32 * 0.017).sin();
            let b = (i as f32 * 0.031).cos();
            let c = (i as f32 * 0.007).sin();
            let v = vec![a, b, c, 1.0];
            raw.push(v.clone());
            idx.insert(DocId(i), emb(v)).await.unwrap();
        }

        let mut agree = 0;
        for (qi, q) in raw.iter().enumerate().take(50) {
            let qn = normalize(q);
            // brute-force nearest (excluding self via distance, self is nearest=0)
            let mut bf: Vec<(f32, u64)> = raw
                .iter()
                .enumerate()
                .map(|(j, v)| (distance(&qn, &normalize(v)), j as u64))
                .collect();
            bf.sort_by(|a, b| a.0.total_cmp(&b.0));
            let truth = bf[0].1;

            let hits = idx.search(&emb(q.clone()), 1).await.unwrap();
            if hits[0].0 == DocId(truth) {
                agree += 1;
            }
            let _ = qi;
        }
        assert!(agree >= 47, "HNSW top-1 recall too low: {agree}/50");
    }

    #[tokio::test]
    async fn empty_index_returns_empty() {
        let idx = HnswIndex::default();
        assert!(idx
            .search(&emb(vec![1.0, 0.0]), 5)
            .await
            .unwrap()
            .is_empty());
        assert_eq!(idx.len().await.unwrap(), 0);
    }

    #[tokio::test]
    async fn upsert_updates_vector_not_count() {
        let idx = HnswIndex::default();
        idx.insert(DocId(1), emb(vec![1.0, 0.0])).await.unwrap();
        idx.insert(DocId(1), emb(vec![0.0, 1.0])).await.unwrap();
        assert_eq!(idx.len().await.unwrap(), 1);
        let hits = idx.search(&emb(vec![0.0, 1.0]), 1).await.unwrap();
        assert_eq!(hits[0].0, DocId(1));
        assert!(hits[0].1.value() > 0.9);
    }

    #[tokio::test]
    async fn top_k_bounds_results() {
        let idx = HnswIndex::default();
        for i in 0..20u64 {
            idx.insert(DocId(i), emb(vec![i as f32, 1.0]))
                .await
                .unwrap();
        }
        let hits = idx.search(&emb(vec![5.0, 1.0]), 3).await.unwrap();
        assert_eq!(hits.len(), 3);
    }
}
