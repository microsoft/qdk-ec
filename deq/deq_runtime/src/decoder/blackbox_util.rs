use crate::decoder::blackbox_decoder::{DecodingHypergraph, ParityFactor};
use crate::misc::bit_vector::to_sparse_indices;
use crate::util::BitVector;
use hashbrown::HashSet;
use std::collections::BTreeMap;

/// Hypergraph indices of the hyperedges a core decoder should be built from:
/// those with a usable prior probability.
///
/// The decoding hypergraph may carry mechanisms with probability zero so their
/// stable edge indices remain available for shot-scoped updates. Core solvers
/// should omit those infinite-weight edges until a reweight makes them usable.
pub fn active_edge_indices(hypergraph: &DecodingHypergraph) -> Vec<u64> {
    hypergraph
        .hyperedges
        .iter()
        .enumerate()
        .filter(|(_, hyperedge)| hyperedge.probability > 0.0)
        .map(|(index, _)| index as u64)
        .collect()
}

pub fn is_parity_factor(
    decoding_hypergraph: &DecodingHypergraph,
    parity_factor: &ParityFactor,
    syndrome: &BitVector,
) -> bool {
    let mut selected_edges = HashSet::with_capacity(parity_factor.subgraph.len());
    let mut flips = HashSet::<u64>::new();
    for &edge_index in &parity_factor.subgraph {
        if !selected_edges.insert(edge_index) {
            return false;
        }
        let Ok(edge_index) = usize::try_from(edge_index) else {
            return false;
        };
        let Some(edge) = decoding_hypergraph.hyperedges.get(edge_index) else {
            return false;
        };
        for &vertex in &edge.vertices {
            if !flips.insert(vertex) {
                flips.remove(&vertex);
            }
        }
    }

    let syndrome = to_sparse_indices(syndrome);
    let mut flips: Vec<u64> = flips.into_iter().collect();
    flips.sort_unstable();
    syndrome == flips
}

/// Check a decoder's correction, unless it gave up.
///
/// # Panics
/// Panics if the correction does not explain the syndrome.
pub fn assert_parity_factor(decoding_hypergraph: &DecodingHypergraph, parity_factor: &ParityFactor, syndrome: &BitVector) {
    assert!(
        parity_factor.gave_up || is_parity_factor(decoding_hypergraph, parity_factor, syndrome),
        "the provided parity factor does not match the syndrome: parity factor {parity_factor:?}, syndrome {syndrome:?}"
    );
}

/// Warns that a decoder failed on a window after one on which it gave up. Nothing may explain the checks that are left
/// then, so this is no error, but decoders do not say whether they failed for another reason.
pub(crate) fn warn_of_failure_after_missing(error: &tonic::Status) {
    static WARNINGS: std::sync::Mutex<Warnings> = std::sync::Mutex::new(Warnings(BTreeMap::new()));
    if let Some(times) = WARNINGS.lock().unwrap().count(error.message()) {
        eprintln!(
            "warning: the decoder failed after it had given up on an earlier window ({times}x so far): {}",
            error.message()
        );
    }
}

/// How often each message came, so that a long program prints it only the first, second, fourth, eighth... time.
struct Warnings(BTreeMap<String, u64>);

impl Warnings {
    const MOST_MESSAGES: usize = 100;

    /// How often this message came, if it is to be printed now. Further messages count as one.
    fn count(&mut self, message: &str) -> Option<u64> {
        let is_new = !self.0.contains_key(message);
        let message = if is_new && self.0.len() >= Self::MOST_MESSAGES {
            ""
        } else {
            message
        };
        let times = self.0.entry(message.into()).or_default();
        *times += 1;
        times.is_power_of_two().then_some(*times)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_repeated_warning_becomes_rare_but_does_not_hide_others() {
        let mut warnings = Warnings(BTreeMap::new());
        let printed: Vec<_> = (0..20).filter_map(|_| warnings.count("no matching")).collect();
        assert_eq!(printed, [1, 2, 4, 8, 16]);
        assert_eq!(warnings.count("out of memory"), Some(1));
        for message in 2..Warnings::MOST_MESSAGES {
            assert_eq!(warnings.count(&message.to_string()), Some(1));
        }
        let printed: Vec<_> = (0..8)
            .filter_map(|message| warnings.count(&format!("more {message}")))
            .collect();
        assert_eq!(printed, [1, 2, 4, 8]);
        assert_eq!(warnings.count("out of memory"), Some(2));
    }

    fn single_edge_graph() -> DecodingHypergraph {
        DecodingHypergraph {
            vertex_num: 1,
            hyperedges: vec![crate::decoder::blackbox_decoder::Hyperedge {
                observable_flips: None,
                vertices: vec![0],
                probability: 0.1,
            }],
        }
    }

    #[test]
    fn parity_factor_rejects_invalid_and_duplicate_edges() {
        let hypergraph = single_edge_graph();
        let syndrome = crate::misc::bit_vector::from_sparse_indices(1, &[0]);

        assert!(is_parity_factor(&hypergraph, &ParityFactor::from(vec![0]), &syndrome));
        assert!(!is_parity_factor(&hypergraph, &ParityFactor::from(vec![1]), &syndrome));
        assert!(!is_parity_factor(&hypergraph, &ParityFactor::from(vec![0, 0]), &syndrome));
    }

    #[test]
    fn only_a_decoder_that_gave_up_may_leave_the_syndrome_unexplained() {
        let syndrome = crate::misc::bit_vector::from_sparse_indices(1, &[0]);
        let check = |edges: Vec<u64>, gave_up| {
            let correction = ParityFactor {
                gave_up,
                ..ParityFactor::from(edges)
            };
            std::panic::catch_unwind(|| assert_parity_factor(&single_edge_graph(), &correction, &syndrome)).is_ok()
        };
        assert!(check(vec![0], false));
        assert!(check(vec![], true));
        assert!(!check(vec![], false));
    }
}
