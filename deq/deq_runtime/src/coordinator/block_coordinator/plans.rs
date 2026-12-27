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

/// Where the window's own error model lands: its type and the read check each
/// of its local and remote check models is, with the remote's bias.
#[derive(Clone, Hash, PartialEq, Eq)]
pub(super) struct ErrorPattern {
    pub etype: u64,
    pub local: Option<usize>,
    pub remotes: Vec<Option<(usize, usize)>>,
}

/// Where another error model touching the window lands: its type, the window
/// vertex each of its local and remote check models starts at, and whether it
/// only opens a boundary.
#[derive(Clone, Hash, PartialEq, Eq)]
pub(super) struct Placement {
    pub etype: u64,
    pub local: Option<usize>,
    pub remotes: Vec<Option<usize>>,
    pub boundary: bool,
}

/// The hyperedges another error model adds to a window, each its sorted
/// vertices and probability bits, sorted. A boundary contribution has one
/// single-vertex hyperedge for each vertex the model's errors touch, with the
/// largest probability among them, whatever the model's type.
type Contribution = Vec<(Vec<u64>, u64)>;

/// A window's shape. Only what its hypergraph depends on is kept: the read check
/// models' check counts, its own errors, which its frame task corrects, and the
/// hyperedges other error models add, so windows differing only in the types of
/// their neighbours share a template.
#[derive(Hash, PartialEq, Eq)]
pub(super) struct WindowKey {
    pub checks: Vec<usize>,
    pub owned: ErrorPattern,
    /// The contributions of the other error models, sorted.
    pub projected: Vec<u32>,
}

pub(super) struct Template {
    pub graph: Arc<SharedDecodingHypergraph>,
    pub edge_errors: Vec<Option<usize>>,
    pub isolated: Vec<usize>,
    pub starts: Vec<usize>,
    pub hypergraph_id: OnceLock<u64>,
}

/// Templates by window shape, with the contributions their keys name, kept by
/// the coordinator across shots.
#[derive(Default)]
pub(super) struct Templates {
    windows: HashMap<WindowKey, Arc<Template>>,
    placements: HashMap<Placement, u32>,
    contribution_ids: HashMap<Arc<Contribution>, u32>,
    contributions: Vec<Arc<Contribution>>,
}

pub(super) type TemplateCache = Arc<Mutex<Templates>>;

impl Templates {
    /// The number of templates built.
    #[cfg(all(test, feature = "mwpm"))]
    pub(super) fn len(&self) -> usize {
        self.windows.len()
    }

    /// The contribution of an error model placed at `placement`, interned.
    pub(super) fn contribution(
        &mut self,
        placement: Placement,
        errors: &HashMap<u64, Arc<bin::ErrorModelType>>,
        limit: usize,
    ) -> Result<u32, String> {
        if let Some(&id) = self.placements.get(&placement) {
            return Ok(id);
        }
        if self.placements.len() == limit {
            return Err("block decoder placement limit exceeded".into());
        }
        let mut contribution: Contribution = errors[&placement.etype]
            .errors
            .iter()
            .filter_map(|error| {
                let mut vertices: Vec<u64> = error
                    .checks
                    .iter()
                    .filter_map(|check| {
                        let start = match check.remote_check_model {
                            Some(remote) => placement.remotes[usize::try_from(remote).unwrap()],
                            None => placement.local,
                        };
                        start.map(|start| u64::try_from(start).unwrap() + check.check_index)
                    })
                    .collect();
                vertices.sort_unstable();
                (!vertices.is_empty()).then(|| (vertices, error.probability.to_bits()))
            })
            .collect();
        if placement.boundary {
            let mut largest: HashMap<u64, f64> = HashMap::new();
            for (vertices, probability) in &contribution {
                for &vertex in vertices {
                    let entry = largest.entry(vertex).or_insert(0.0);
                    *entry = entry.max(f64::from_bits(*probability));
                }
            }
            contribution = largest
                .into_iter()
                .map(|(vertex, probability)| (vec![vertex], probability.to_bits()))
                .collect();
        }
        contribution.sort_unstable();
        let id = if let Some(&id) = self.contribution_ids.get(&contribution) {
            id
        } else {
            let id = u32::try_from(self.contributions.len()).map_err(|_| "block decoder contribution overflow")?;
            let contribution = Arc::new(contribution);
            self.contributions.push(Arc::clone(&contribution));
            self.contribution_ids.insert(contribution, id);
            id
        };
        self.placements.insert(placement, id);
        Ok(id)
    }

    /// The template of windows shaped like `key`, built if new.
    pub(super) fn template(
        &mut self,
        key: WindowKey,
        errors: &HashMap<u64, Arc<bin::ErrorModelType>>,
        limit: usize,
    ) -> Result<Arc<Template>, String> {
        if let Some(template) = self.windows.get(&key) {
            return Ok(Arc::clone(template));
        }
        if self.windows.len() == limit {
            return Err("block decoder template limit exceeded".into());
        }
        let template = Arc::new(Template::build(&key, &self.contributions, errors));
        self.windows.insert(key, Arc::clone(&template));
        Ok(template)
    }
}

pub(super) struct WindowPlan {
    pub template: Arc<Template>,
    pub checks: Vec<usize>,
    pub predecessors: Vec<usize>,
    pub last_input: usize,
}

impl Template {
    /// The decoding hypergraph of windows shaped like `key`. Its own errors that
    /// reach outside the window are left to later windows; other error models'
    /// are projected onto the window.
    fn build(
        key: &WindowKey,
        contributions: &[Arc<Contribution>],
        errors: &HashMap<u64, Arc<bin::ErrorModelType>>,
    ) -> Template {
        const OWNED: usize = 0;
        const PROJECTED: usize = 1;
        let mut starts = Vec::with_capacity(key.checks.len());
        let mut vertices = 0;
        for &count in &key.checks {
            starts.push(vertices);
            vertices += count;
        }
        let mut hyperedges = Vec::new();
        let mut references = Vec::new();
        let owned = &key.owned;
        for (error_index, error) in errors[&owned.etype].errors.iter().enumerate() {
            let incidence: Option<Vec<u64>> = error
                .checks
                .iter()
                .map(|check| {
                    let target = match check.remote_check_model {
                        Some(remote) => owned.remotes[usize::try_from(remote).unwrap()],
                        None => owned.local.map(|local| (local, 0)),
                    };
                    target.map(|(local, bias)| u64::try_from(starts[local] + bias).unwrap() + check.check_index)
                })
                .collect();
            if let Some(incidence) = incidence.filter(|incidence| !incidence.is_empty()) {
                hyperedges.push(Hyperedge {
                    vertices: incidence,
                    probability: error.probability,
                    observable_flips: None,
                });
                references.push(ErrorIndex { eid: OWNED, error_index });
            }
        }
        for &id in &key.projected {
            for (vertices, probability) in contributions[usize::try_from(id).unwrap()].iter() {
                hyperedges.push(Hyperedge {
                    vertices: vertices.clone(),
                    probability: f64::from_bits(*probability),
                    observable_flips: None,
                });
                references.push(ErrorIndex {
                    eid: PROJECTED,
                    error_index: 0,
                });
            }
        }
        let graph = DecodingHypergraph {
            vertex_num: u64::try_from(vertices).unwrap(),
            hyperedges,
        };
        let flips = vec![Vec::new(); references.len()];
        let prepared = deduplicate_decoder_input(&graph, &references, &flips, |error| error.eid);
        let edge_errors = prepared
            .representatives
            .iter()
            .map(|error| (error.eid == OWNED).then_some(error.error_index))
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
