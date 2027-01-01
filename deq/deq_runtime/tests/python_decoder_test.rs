#![cfg(feature = "python")]

//! A small decoder in Python that needs no third-party package.

use deq_runtime::decoder::DecoderType;
use deq_runtime::decoder::blackbox_decoder::{DecodingHypergraph, DecodingProblem, Hyperedge};
use deq_runtime::misc::bit_vector::from_sparse_indices;
use std::io::Write;

const FIRST_EDGE_OF_EACH_DEFECT: &str = "
class Decoder:
    def __init__(self, hypergraph, config):
        self.edges = [edge.vertices for edge in hypergraph.hyperedges]

    def decode(self, syndrome):
        return [self.edges.index([vertex]) for vertex in syndrome]

    def reset(self):
        pass
";

#[tokio::test]
async fn its_edges_are_the_correction() {
    let mut file = tempfile::Builder::new().suffix(".py").tempfile().unwrap();
    file.write_all(FIRST_EDGE_OF_EACH_DEFECT.as_bytes()).unwrap();
    let decoder = DecoderType::BlackBoxPython.create(serde_json::json!({"file": file.path(), "parallel": 1}));
    let edge = |vertex| Hyperedge {
        vertices: vec![vertex],
        probability: 0.1,
        observable_flips: None,
    };
    let problem = DecodingProblem {
        hypergraph: Some(DecodingHypergraph {
            vertex_num: 3,
            hyperedges: vec![edge(2), edge(1), edge(0)],
        }),
        syndrome: Some(from_sparse_indices(3, &[0, 1])),
        ..Default::default()
    };
    let correction = decoder.decode(problem).await.unwrap();
    assert_eq!(correction.subgraph, [2, 1]);
}
