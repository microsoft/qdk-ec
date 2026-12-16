//! A library's types, checked and compiled once and shared by every shot.

use crate::bin;
use hashbrown::HashMap;
use std::sync::Arc;

/// The frame bits of a gadget type's ports.
pub(super) struct PortLayout {
    /// Each input port's bits.
    pub inputs: Vec<usize>,
    pub input_bits: usize,
    pub output_bits: usize,
    /// Where each output port's bits start in the gadget's frame.
    pub output_offsets: Vec<usize>,
}

/// A library's types, checked and compiled once for every shot.
pub(super) struct LibraryTypes {
    pub gadget_types: HashMap<u64, Arc<bin::GadgetType>>,
    pub port_bits: HashMap<u64, usize>,
    /// Each gadget type's frame bits per port, if its port types are known.
    pub port_layouts: HashMap<u64, Arc<PortLayout>>,
    pub check_types: HashMap<u64, bin::CheckModelType>,
    pub error_types: HashMap<u64, Arc<bin::ErrorModelType>>,
    pub compiled_checks: HashMap<u64, Arc<CompiledCheckType>>,
    pub error_limits: HashMap<u64, ErrorLimits>,
}

impl LibraryTypes {
    /// Check and compile the types of `library`, which must not carry a program.
    ///
    /// # Errors
    /// Rejects programs, duplicate or unsupported types.
    pub fn new(library: &bin::Library) -> Result<Self, String> {
        if !library.program.is_empty() {
            return Err("block coordinator loads types only; instructions arrive through ExecuteBatch".into());
        }
        let mut types = Self {
            gadget_types: HashMap::new(),
            port_bits: HashMap::new(),
            port_layouts: HashMap::new(),
            check_types: HashMap::new(),
            error_types: HashMap::new(),
            compiled_checks: HashMap::new(),
            error_limits: HashMap::new(),
        };
        for kind in &library.gadget_types {
            if kind.loss_model.is_some() {
                return Err("block coordinator does not support loss models".into());
            }
            if types.gadget_types.insert(kind.gtype, Arc::new(kind.clone())).is_some() {
                return Err(format!("duplicate gadget type {}", kind.gtype));
            }
        }
        for kind in &library.port_types {
            types.port_bits.insert(kind.ptype, kind.observables.len());
        }
        for kind in types.gadget_types.values() {
            let bits = |ports: &[bin::gadget_type::Port]| {
                ports
                    .iter()
                    .map(|port| types.port_bits.get(&port.ptype).copied())
                    .collect::<Option<Vec<_>>>()
            };
            if let (Some(inputs), Some(outputs)) = (bits(&kind.inputs), bits(&kind.outputs)) {
                let output_offsets = outputs
                    .iter()
                    .scan(0, |offset, &bits| {
                        let start = *offset;
                        *offset += bits;
                        Some(start)
                    })
                    .collect();
                let layout = PortLayout {
                    input_bits: inputs.iter().sum(),
                    output_bits: outputs.iter().sum(),
                    inputs,
                    output_offsets,
                };
                types.port_layouts.insert(kind.gtype, Arc::new(layout));
            }
        }
        for kind in &library.check_model_types {
            types
                .compiled_checks
                .insert(kind.ctype, compile_check_type(kind.ctype, kind)?);
            if types.check_types.insert(kind.ctype, kind.clone()).is_some() {
                return Err(format!("duplicate check model type {}", kind.ctype));
            }
        }
        for kind in &library.error_model_types {
            if kind
                .errors
                .iter()
                .any(|error| !error.probability.is_finite() || !(0.0..0.5).contains(&error.probability))
            {
                return Err("block coordinator requires fixed error probabilities in [0, 0.5)".into());
            }
            types.error_limits.insert(kind.etype, error_limits(kind)?);
            if types.error_types.insert(kind.etype, Arc::new(kind.clone())).is_some() {
                return Err(format!("duplicate error model type {}", kind.etype));
            }
        }
        Ok(types)
    }
}

pub(super) struct CompiledCheckType {
    pub id: u64,
    /// Each source's largest measurement index read.
    pub source_limits: Vec<(usize, usize)>,
    /// The measurements each source contributes, `(source, count, position)`:
    /// a syndrome task lays them out from `position` on, a multiple of 8.
    pub spans: Vec<(usize, usize, usize)>,
    /// The laid-out measurement count, padded to whole bytes per span.
    pub positions: usize,
    /// Whether each check is naturally flipped.
    pub bias: Vec<bool>,
    /// Each check's term positions, concatenated, and where each check ends.
    pub terms: Vec<u32>,
    pub row_ends: Vec<u32>,
}

pub(super) struct ErrorLimits {
    pub residual_bits: usize,
    pub readout_bits: usize,
    pub checks: Vec<(Option<usize>, usize)>,
}

/// Compile a check model type into XOR rows over `(source, measurement)` terms,
/// where source 0 is the owning gadget and `r + 1` its remote gadget `r`.
pub(super) fn compile_check_type(ctype: u64, kind: &bin::CheckModelType) -> Result<Arc<CompiledCheckType>, String> {
    let mut rows = Vec::with_capacity(kind.checks.len());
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
        rows.push(terms);
    }
    let mut source_limits: Vec<(usize, usize)> = limits.into_iter().collect();
    source_limits.sort_unstable();
    let mut spans = Vec::with_capacity(source_limits.len());
    let mut offsets = HashMap::new();
    let mut positions = 0;
    for &(source, limit) in &source_limits {
        spans.push((source, limit + 1, positions));
        offsets.insert(source, positions);
        positions += (limit + 1).div_ceil(8) * 8;
    }
    let mut terms = Vec::new();
    let mut row_ends = Vec::with_capacity(rows.len());
    for row in &rows {
        for &(source, bit) in row {
            terms.push(u32::try_from(offsets[&source] + bit).map_err(|_| "check terms span too many measurements")?);
        }
        row_ends.push(u32::try_from(terms.len()).map_err(|_| "too many check terms")?);
    }
    Ok(Arc::new(CompiledCheckType {
        id: ctype,
        source_limits,
        spans,
        positions,
        bias: kind.checks.iter().map(|check| check.naturally_flipped).collect(),
        terms,
        row_ends,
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
