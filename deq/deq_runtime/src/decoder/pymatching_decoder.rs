//! Minimum-weight perfect matching decoder backed by `PyMatching`'s sparse blossom.
//!
//! The graph is the one [`super::mwpm_decoder`] matches: degree-one errors are
//! boundary edges, degree-two errors ordinary edges, and other hyperedges are
//! excluded. Of parallel edges only the most likely is kept, so the endpoints
//! of each edge `PyMatching` matches name the hyperedge it stands for.

use crate::decoder::backend::{DecodeError, DecodeRequest, DecoderFactory, DecoderInstance, ExecutorConfig};
use crate::decoder::blackbox_decoder::{DecodingHypergraph, Hyperedge, ParityFactor};
use crate::misc::bit_vector::to_sparse_indices;
use hashbrown::HashMap;
use pymatching_cxx::{EdgeInput, RawMatchingHandle};
use serde::{Deserialize, Serialize};
use std::sync::{Arc, Mutex, PoisonError};
#[cfg(feature = "cli")]
use structdoc::StructDoc;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "cli", derive(StructDoc))]
#[serde(deny_unknown_fields)]
pub struct PyMatchingDecoderConfig {
    #[serde(flatten)]
    pub executor: ExecutorConfig,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Endpoints {
    Boundary(usize),
    Pair(usize, usize),
}

struct MatchingEdge {
    endpoints: Endpoints,
    hyperedge: u64,
    probability: f64,
    log_odds: f64,
}

/// The matching graph of one hypergraph, shared by every instance built from it.
struct PreparedGraph {
    detectors: usize,
    edges: Vec<MatchingEdge>,
}

impl PreparedGraph {
    fn new(hypergraph: &DecodingHypergraph) -> Result<Self, String> {
        let detectors = usize::try_from(hypergraph.vertex_num).map_err(|_| "detector count does not fit in usize")?;
        let mut edges = Vec::<MatchingEdge>::new();
        let mut positions = HashMap::<Endpoints, usize>::new();
        for (index, hyperedge) in hypergraph.hyperedges.iter().enumerate() {
            if !usable_edge(hyperedge) {
                continue;
            }
            let vertex = |position: usize| {
                usize::try_from(hyperedge.vertices[position]).map_err(|_| "detector index does not fit in usize")
            };
            let endpoints = if hyperedge.vertices.len() == 1 {
                Endpoints::Boundary(vertex(0)?)
            } else {
                let (left, right) = (vertex(0)?, vertex(1)?);
                Endpoints::Pair(left.min(right), left.max(right))
            };
            let probability = hyperedge.probability;
            let log_odds = (-probability).ln_1p() - probability.ln();
            let hyperedge = u64::try_from(index).map_err(|_| "hyperedge index does not fit in u64")?;
            if let Some(&position) = positions.get(&endpoints) {
                let edge: &mut MatchingEdge = &mut edges[position];
                if log_odds < edge.log_odds {
                    edge.hyperedge = hyperedge;
                    edge.probability = probability;
                    edge.log_odds = log_odds;
                }
            } else {
                positions.insert(endpoints, edges.len());
                edges.push(MatchingEdge {
                    endpoints,
                    hyperedge,
                    probability,
                    log_odds,
                });
            }
        }
        Ok(Self { detectors, edges })
    }

    fn matching(&self) -> Result<RawMatchingHandle, String> {
        let mut matching = RawMatchingHandle::with_num_nodes(self.detectors);
        for edge in &self.edges {
            // Matching uses the weight; PyMatching reads the probability only to sample noise.
            let input = EdgeInput {
                fault_ids: Vec::new(),
                weight: edge.log_odds,
                error_probability: edge.probability,
            };
            match edge.endpoints {
                Endpoints::Boundary(node) => matching.add_boundary_edge(node, &input),
                Endpoints::Pair(left, right) => matching.add_edge(left, right, &input),
            }
            .map_err(|error| error.what().to_string())?;
        }
        Ok(matching)
    }
}

/// A native matcher that may move between threads.
struct Matcher(RawMatchingHandle);

// SAFETY: the C++ matcher keeps no thread-affine state (no thread-locals or
// thread identities), and it is only reached through `&mut` by one owner at a
// time (an instance's worker, or the factory's mutex), so moving it is sound.
unsafe impl Send for Matcher {}

impl Matcher {
    /// The matcher of `prepared`, ready to decode.
    fn new(prepared: &PreparedGraph) -> Result<Self, String> {
        let matching = prepared.matching()?;
        // PyMatching builds its matcher on the first decode; build it here instead, off the decoding path.
        matching
            .decode_to_edges_array(&vec![0; prepared.detectors], false)
            .map_err(|error| error.what().to_string())?;
        Ok(Self(matching))
    }
}

pub struct PyMatchingDecoderInstance {
    matching: Matcher,
    hyperedges: Arc<HashMap<Endpoints, u64>>,
    syndrome: Vec<u8>,
}

impl DecoderInstance for PyMatchingDecoderInstance {
    fn validate_hypergraph(hypergraph: &DecodingHypergraph, config: &serde_json::Value) -> Result<(), String> {
        serde_json::from_value::<PyMatchingDecoderConfig>(config.clone()).map_err(|error| error.to_string())?;
        for (index, hyperedge) in hypergraph.hyperedges.iter().enumerate() {
            if hyperedge.vertices.len() <= 2 && hyperedge.probability > 0.5 {
                return Err(format!(
                    "PyMatching hyperedge {index} probability must not exceed 0.5, got {}",
                    hyperedge.probability
                ));
            }
        }
        Ok(())
    }

    fn new(hypergraph: &DecodingHypergraph, config: &serde_json::Value) -> Self {
        let factory = Self::prepare(hypergraph, config).expect("invalid PyMatching graph");
        factory(hypergraph, config)
    }

    fn prepare(hypergraph: &DecodingHypergraph, config: &serde_json::Value) -> Result<DecoderFactory<Self>, String> {
        serde_json::from_value::<PyMatchingDecoderConfig>(config.clone()).map_err(|error| error.to_string())?;
        let prepared = PreparedGraph::new(hypergraph)?;
        let first = Mutex::new(Some(Matcher::new(&prepared)?));
        let hyperedges = Arc::new(
            prepared
                .edges
                .iter()
                .map(|edge| (edge.endpoints, edge.hyperedge))
                .collect::<HashMap<_, _>>(),
        );
        Ok(Arc::new(move |_, _| {
            let first = first.lock().unwrap_or_else(PoisonError::into_inner).take();
            let matching = first.unwrap_or_else(|| Matcher::new(&prepared).expect("prepared PyMatching graph must build"));
            Self {
                matching,
                hyperedges: Arc::clone(&hyperedges),
                syndrome: vec![0; prepared.detectors],
            }
        }))
    }

    fn decode(&mut self, request: DecodeRequest<'_>) -> Result<ParityFactor, DecodeError> {
        let defects = to_sparse_indices(request.syndrome);
        if defects.is_empty() {
            return Ok(ParityFactor { subgraph: Vec::new() });
        }
        let defects = defects
            .into_iter()
            .map(|vertex| {
                usize::try_from(vertex)
                    .ok()
                    .filter(|&vertex| vertex < self.syndrome.len())
                    .ok_or_else(|| DecodeError::InvalidInput(format!("syndrome vertex {vertex} is not a detector")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        for &vertex in &defects {
            self.syndrome[vertex] = 1;
        }
        let matched = self.matching.0.decode_to_edges_array(&self.syndrome, false);
        for &vertex in &defects {
            self.syndrome[vertex] = 0;
        }
        let matched = matched.map_err(|error| DecodeError::Backend(format!("PyMatching failed: {}", error.what())))?;
        let mut subgraph = Vec::with_capacity(matched.data.len() / 2);
        for pair in matched.data.as_chunks::<2>().0 {
            let endpoints = match (usize::try_from(pair[0]), usize::try_from(pair[1])) {
                (Ok(node), Err(_)) => Endpoints::Boundary(node),
                (Ok(left), Ok(right)) => Endpoints::Pair(left.min(right), left.max(right)),
                (Err(_), _) => {
                    return Err(DecodeError::Backend(format!(
                        "PyMatching matched an edge {pair:?} without a detector"
                    )));
                }
            };
            subgraph.push(*self.hyperedges.get(&endpoints).ok_or_else(|| {
                DecodeError::Backend(format!("PyMatching matched {pair:?}, which is not an edge of the graph"))
            })?);
        }
        subgraph.sort_unstable();
        Ok(ParityFactor { subgraph })
    }

    fn reset(&mut self) {}
}

fn usable_edge(hyperedge: &Hyperedge) -> bool {
    hyperedge.probability != 0.0 && (1..=2).contains(&hyperedge.vertices.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::misc::bit_vector::from_sparse_indices;
    use serde_json::json;

    fn hyperedge(vertices: &[u64], probability: f64) -> Hyperedge {
        Hyperedge {
            vertices: vertices.to_vec(),
            probability,
            observable_flips: None,
        }
    }

    fn decode(instance: &mut PyMatchingDecoderInstance, size: u64, defects: &[u64]) -> Result<Vec<u64>, DecodeError> {
        let syndrome = from_sparse_indices(size, defects);
        instance
            .decode(DecodeRequest {
                syndrome: &syndrome,
                decoder_seed: None,
                reweights: &[],
                loss: None,
            })
            .map(|factor| factor.subgraph)
    }

    #[test]
    fn matched_edges_name_the_original_hyperedges() {
        // A repetition-code chain 0-1-2 with boundaries at both ends, a hyperedge
        // and a zero-probability edge to skip, and a less likely parallel edge.
        let graph = DecodingHypergraph {
            vertex_num: 3,
            hyperedges: vec![
                hyperedge(&[0, 1, 2], 0.1),
                hyperedge(&[0], 0.1),
                hyperedge(&[0, 1], 0.1),
                hyperedge(&[1, 0], 0.01),
                hyperedge(&[1, 2], 0.1),
                hyperedge(&[2], 0.1),
                hyperedge(&[1], 0.0),
            ],
        };
        let config = json!({});
        let factory = PyMatchingDecoderInstance::prepare(&graph, &config).unwrap();
        let mut instance = factory(&graph, &config);
        assert_eq!(decode(&mut instance, 3, &[0, 1]).unwrap(), vec![2]);
        assert_eq!(decode(&mut instance, 3, &[0]).unwrap(), vec![1]);
        assert_eq!(decode(&mut instance, 3, &[1, 2]).unwrap(), vec![4]);
        assert_eq!(decode(&mut instance, 3, &[0, 2]).unwrap(), vec![1, 5]);
        assert_eq!(decode(&mut instance, 3, &[]).unwrap(), Vec::<u64>::new());
        // PyMatching keeps the probability of the more likely parallel edge.
        assert!((instance.matching.0.edge_data(0, 1).unwrap().error_probability - 0.1).abs() < 1e-12);
        assert!((instance.matching.0.boundary_edge_data(2).unwrap().error_probability - 0.1).abs() < 1e-12);
        let mut second = factory(&graph, &config);
        assert_eq!(decode(&mut second, 3, &[0, 1]).unwrap(), vec![2]);
        assert_eq!(decode(&mut instance, 3, &[1, 2]).unwrap(), vec![4]);
    }

    /// An `size` × `size` grid whose rows end in boundaries, with varied probabilities.
    fn grid(size: u64) -> DecodingHypergraph {
        let mut hyperedges = Vec::new();
        let probability = |index: usize| 0.01 + 0.002 * f64::from(u32::try_from(index % 17).unwrap());
        for row in 0..size {
            for column in 0..size {
                let vertex = row * size + column;
                if column + 1 < size {
                    hyperedges.push(hyperedge(&[vertex, vertex + 1], probability(hyperedges.len())));
                }
                if row + 1 < size {
                    hyperedges.push(hyperedge(&[vertex, vertex + size], probability(hyperedges.len())));
                }
            }
            hyperedges.push(hyperedge(&[row * size], probability(hyperedges.len())));
            hyperedges.push(hyperedge(&[row * size + size - 1], probability(hyperedges.len())));
        }
        DecodingHypergraph {
            vertex_num: size * size,
            hyperedges,
        }
    }

    #[cfg(feature = "mwpm")]
    #[test]
    fn instances_find_the_minimum_weight_like_fusion_blossom() {
        let graph = grid(9);
        let config = json!({});
        let mut pymatching = PyMatchingDecoderInstance::new(&graph, &config);
        let mut fusion = crate::decoder::mwpm_decoder::MwpmDecoderInstance::new(&graph, &config);
        let weight = |subgraph: &[u64]| -> f64 {
            subgraph
                .iter()
                .map(|&index| {
                    let probability = graph.hyperedges[usize::try_from(index).unwrap()].probability;
                    (-probability).ln_1p() - probability.ln()
                })
                .sum()
        };
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        for _ in 0..200 {
            let mut defects = Vec::new();
            for vertex in 0..graph.vertex_num {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                if state.is_multiple_of(11) {
                    defects.push(vertex);
                }
            }
            let ours = decode(&mut pymatching, graph.vertex_num, &defects).unwrap();
            let syndrome = from_sparse_indices(graph.vertex_num, &defects);
            let theirs = fusion
                .decode(DecodeRequest {
                    syndrome: &syndrome,
                    decoder_seed: None,
                    reweights: &[],
                    loss: None,
                })
                .unwrap()
                .subgraph;
            fusion.reset();
            // Both match at minimum weight, up to their integer weight rounding; ties may differ.
            let (ours, theirs) = (weight(&ours), weight(&theirs));
            assert!(
                (ours - theirs).abs() <= 0.01 * theirs.max(1.0),
                "{defects:?}: {ours} vs {theirs}"
            );
        }
    }

    #[test]
    fn unmatchable_syndromes_and_likely_errors_are_rejected() {
        let graph = DecodingHypergraph {
            vertex_num: 2,
            hyperedges: vec![hyperedge(&[0, 1], 0.1)],
        };
        let config = json!({});
        let mut instance = PyMatchingDecoderInstance::new(&graph, &config);
        assert!(matches!(decode(&mut instance, 2, &[0]), Err(DecodeError::Backend(_))));
        assert!(matches!(decode(&mut instance, 3, &[2]), Err(DecodeError::InvalidInput(_))));
        assert_eq!(decode(&mut instance, 2, &[0, 1]).unwrap(), vec![0]);
        let likely = DecodingHypergraph {
            vertex_num: 1,
            hyperedges: vec![hyperedge(&[0], 0.6)],
        };
        assert!(PyMatchingDecoderInstance::validate_hypergraph(&likely, &config).is_err());
        let even = DecodingHypergraph {
            vertex_num: 1,
            hyperedges: vec![hyperedge(&[0], 0.5)],
        };
        assert!(PyMatchingDecoderInstance::validate_hypergraph(&even, &config).is_ok());
        assert!(PyMatchingDecoderInstance::validate_hypergraph(&graph, &json!({"unknown": 1})).is_err());
    }
}
