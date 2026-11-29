use super::frame::FrameType;
use crate::bin;
use crate::coordinator::reweight_handler::{deduplicate_decoder_input, edge_isolated_vertices};
use crate::decoder::SharedDecodingHypergraph;
use crate::decoder::blackbox_decoder::{DecodingHypergraph, Hyperedge};
use crate::misc::index::ErrorIndex;
use hashbrown::HashMap;
use std::sync::{Arc, OnceLock};

pub(super) const SYNDROME: usize = 0;
pub(super) const WINDOW: usize = 1;
pub(super) const FRAME: usize = 2;

pub(super) struct CheckType {
    pub id: u64,
    pub rows: Vec<(bool, Vec<(usize, usize)>)>,
    pub source_limits: Vec<(usize, usize)>,
}

pub(super) struct ErrorLimits {
    pub residual_bits: usize,
    pub readout_bits: usize,
    pub checks: Vec<(Option<usize>, usize)>,
}

pub(super) struct CheckPlan {
    pub kind: Arc<CheckType>,
    pub bases: Vec<usize>,
    pub last_input: usize,
}

pub(super) struct FrameInput {
    pub gid: usize,
    pub offset: usize,
    pub bits: usize,
}

pub(super) struct GadgetPlan {
    pub frame: Arc<FrameType>,
    pub inputs: Vec<FrameInput>,
    pub remote_readouts: Vec<(usize, usize)>,
    pub measurement_start: usize,
    pub measurements: usize,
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
    pub hid: OnceLock<u64>,
}

pub(super) struct WindowPlan {
    pub template: Arc<Template>,
    pub checks: Vec<usize>,
    pub predecessors: Vec<usize>,
    pub last_input: usize,
}

pub(super) fn template(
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
    let prepared = deduplicate_decoder_input(&graph, &references, &flips, |error| usize::from(key.errors[error.eid].owned));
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
        hid: OnceLock::new(),
    }
}

/// Compile a check model type into XOR rows over `(source, measurement)` terms,
/// where source 0 is the owning gadget and `r + 1` its remote gadget `r`.
pub(super) fn compile_check_type(ctype: u64, kind: &bin::CheckModelType) -> Result<Arc<CheckType>, String> {
    let mut rows = Vec::new();
    let mut limits: HashMap<usize, usize> = HashMap::new();
    for check in &kind.checks {
        let terms = check
            .measurements
            .iter()
            .map(|term| {
                Ok((
                    term.remote_gadget.map_or(Ok(0), |remote| {
                        usize::try_from(remote)
                            .map(|value| value + 1)
                            .map_err(|_| "remote index overflow")
                    })?,
                    usize::try_from(term.measurement_index).map_err(|_| "measurement index overflow")?,
                ))
            })
            .collect::<Result<Vec<_>, String>>()?;
        for &(source, bit) in &terms {
            limits
                .entry(source)
                .and_modify(|limit| *limit = (*limit).max(bit))
                .or_insert(bit);
        }
        rows.push((check.naturally_flipped, terms));
    }
    Ok(Arc::new(CheckType {
        id: ctype,
        rows,
        source_limits: limits.into_iter().collect(),
    }))
}

/// The largest frame bits and check indices an error model type touches.
pub(super) fn error_limits(kind: &bin::ErrorModelType) -> Result<ErrorLimits, String> {
    let mut residual_bits = 0;
    let mut readout_bits = 0;
    let mut limits: HashMap<Option<usize>, usize> = HashMap::new();
    for error in &kind.errors {
        for &bit in &error.residual {
            residual_bits = residual_bits.max(
                usize::try_from(bit)
                    .ok()
                    .and_then(|bit| bit.checked_add(1))
                    .ok_or("residual index overflow")?,
            );
        }
        for &bit in &error.readout_flips {
            readout_bits = readout_bits.max(
                usize::try_from(bit)
                    .ok()
                    .and_then(|bit| bit.checked_add(1))
                    .ok_or("readout index overflow")?,
            );
        }
        for check in &error.checks {
            let remote = check
                .remote_check_model
                .map(usize::try_from)
                .transpose()
                .map_err(|_| "remote check overflow")?;
            let bit = usize::try_from(check.check_index).map_err(|_| "check index overflow")?;
            limits
                .entry(remote)
                .and_modify(|limit| *limit = (*limit).max(bit))
                .or_insert(bit);
        }
    }
    Ok(ErrorLimits {
        residual_bits,
        readout_bits,
        checks: limits.into_iter().collect(),
    })
}
