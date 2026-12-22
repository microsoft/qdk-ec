//! The plans the planner makes for each gadget, which its tasks follow.
//!
//! A gadget's plans say which slots its syndrome, window, and frame tasks read
//! and how. A window's decoding hypergraph is a [`Template`] shared by every
//! window of the same shape, in this shot and later ones.

use super::frame::FrameType;
use super::types::CompiledCheckType;
use crate::bin;
use crate::coordinator::reweight_handler::{deduplicate_decoder_input, edge_isolated_vertices};
use crate::decoder::SharedDecodingHypergraph;
use crate::decoder::blackbox_decoder::{DecodingHypergraph, Hyperedge};
use crate::misc::index::ErrorIndex;
use hashbrown::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

pub(super) struct CheckPlan {
    pub kind: Arc<CompiledCheckType>,
    /// Each source's gadget and first measurement read, if it has one.
    pub sources: Vec<Option<(usize, usize)>>,
    pub last_input: usize,
}

pub(super) struct FrameInput {
    pub gid: usize,
    pub offset: usize,
    pub bits: usize,
}

/// A readout a conditional correction reads.
pub(super) struct RemoteReadout {
    pub gid: usize,
    /// Its place in the readout history.
    pub index: usize,
    /// The place of the first readout of its gadget.
    pub start: usize,
}

pub(super) struct GadgetPlan {
    pub frame: Arc<FrameType>,
    pub inputs: Vec<FrameInput>,
    pub remote_readouts: Vec<RemoteReadout>,
    pub measurement_count: usize,
    /// The place of its first readout in the readout history.
    pub readout_start: usize,
}

pub(super) struct ErrorPlan {
    pub kind: Arc<bin::ErrorModelType>,
    pub remotes: Vec<Option<(usize, usize)>>,
    pub support: Vec<usize>,
}

#[derive(Clone, Hash, PartialEq, Eq)]
pub(super) struct ErrorPattern {
    pub etype: u64,
    pub local: Option<usize>,
    pub remotes: Vec<Option<(usize, usize)>>,
    pub owned: bool,
}

#[derive(Hash, PartialEq, Eq)]
pub(super) struct WindowKey {
    pub checks: Vec<u64>,
    pub errors: Vec<ErrorPattern>,
}

pub(super) struct Template {
    pub graph: Arc<SharedDecodingHypergraph>,
    pub edge_errors: Vec<Option<usize>>,
    pub isolated: Vec<usize>,
    pub starts: Vec<usize>,
    pub hypergraph_id: OnceLock<u64>,
}

/// Templates by window shape, kept by the coordinator across shots.
pub(super) type TemplateCache = Arc<Mutex<HashMap<WindowKey, Arc<Template>>>>;

pub(super) struct WindowPlan {
    pub template: Arc<Template>,
    pub checks: Vec<usize>,
    pub predecessors: Vec<usize>,
    pub last_input: usize,
}

impl Template {
    /// The decoding hypergraph of windows shaped like `key`.
    pub(super) fn build(
        key: &WindowKey,
        checks: &HashMap<u64, bin::CheckModelType>,
        errors: &HashMap<u64, Arc<bin::ErrorModelType>>,
    ) -> Template {
        let mut starts = Vec::new();
        let mut vertices = 0;
        for ctype in &key.checks {
            starts.push(vertices);
            vertices += checks[ctype].checks.len();
        }
        let mut hyperedges = Vec::new();
        let mut references = Vec::new();
        for (owner, pattern) in key.errors.iter().enumerate() {
            for (error_index, error) in errors[&pattern.etype].errors.iter().enumerate() {
                let mut incidence = Vec::new();
                let mut outside = false;
                for check in &error.checks {
                    let target = if let Some(remote) = check.remote_check_model {
                        pattern.remotes[usize::try_from(remote).unwrap()]
                    } else {
                        pattern.local.map(|local| (local, 0))
                    };
                    if let Some((local, bias)) = target {
                        incidence.push(u64::try_from(starts[local] + bias).unwrap() + check.check_index);
                    } else {
                        outside = true;
                    }
                }
                if pattern.owned && outside {
                    continue;
                }
                if incidence.is_empty() {
                    continue;
                }
                hyperedges.push(Hyperedge {
                    vertices: incidence,
                    probability: error.probability,
                    observable_flips: None,
                });
                references.push(ErrorIndex { eid: owner, error_index });
            }
        }
        let graph = DecodingHypergraph {
            vertex_num: u64::try_from(vertices).unwrap(),
            hyperedges,
        };
        let flips = vec![Vec::new(); references.len()];
        let prepared =
            deduplicate_decoder_input(&graph, &references, &flips, |error| usize::from(key.errors[error.eid].owned));
        let edge_errors = prepared
            .representatives
            .iter()
            .map(|error| key.errors[error.eid].owned.then_some(error.error_index))
            .collect();
        let isolated = edge_isolated_vertices(&prepared.hypergraph)
            .into_iter()
            .map(|value| usize::try_from(value).unwrap())
            .collect();
        Template {
            graph: Arc::new(SharedDecodingHypergraph::new(prepared.hypergraph)),
            edge_errors,
            isolated,
            starts,
            hypergraph_id: OnceLock::new(),
        }
    }
}
