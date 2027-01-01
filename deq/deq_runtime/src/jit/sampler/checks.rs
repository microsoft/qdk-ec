//! Which checks of a gadget fire, found from measurements alone, as the program that reads them finds it.
//!
//! A check compares measurements of a gadget with each other and with the stabilizers of its input ports, whose values follow
//! from measurements of earlier gadgets. [`CheckPlans::evaluate`] therefore takes these values and returns those of the output
//! ports. The caller keeps them, so that it can follow any part of a program that is decided as it runs. Lost measurements count as the values that they are reported with.

use super::linear::BitMap;
use super::{JitSampleError, Result};
use crate::jit::{JitGadgetType, JitLibrary, jit_gadget_type::Check};
use hashbrown::HashMap;
use std::ops::Range;

/// The checks of every gadget type of a library.
pub struct CheckPlans {
    types: HashMap<u64, Plan>,
}

/// The values of a port's stabilizers that the measurements so far predict.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StabilizerValues {
    ptype: u64,
    words: Vec<u64>,
}

impl StabilizerValues {
    /// The values, 64 per word with the first in the least significant bit.
    #[must_use]
    pub fn words(&self) -> &[u64] {
        &self.words
    }
}

/// Buffers that a thread reuses.
#[derive(Default)]
pub struct CheckScratch {
    state: Vec<u64>,
    fired: Vec<usize>,
}

struct Plan {
    name: String,
    measurements: usize,
    inputs: Vec<Port>,
    outputs: Vec<Port>,
    /// Computes the checks in the state, which has words for the finished checks, the output ports, the measurements and the
    /// input ports.
    map: BitMap,
    /// The checks for measurements and inputs of 0.
    flips: Vec<u64>,
    finished_words: usize,
}

struct Port {
    ptype: u64,
    /// Where its stabilizers are. Every port starts at a new word.
    bits: Range<usize>,
}

impl Port {
    fn words(&self) -> Range<usize> {
        self.bits.start / 64..self.bits.end.div_ceil(64)
    }
}

/// Lay out the ports from word `start` on. Returns the first word after them, too.
fn ports(ptypes: impl Iterator<Item = u64>, sizes: &HashMap<u64, usize>, start: usize) -> Option<(Vec<Port>, usize)> {
    let mut end = start;
    let ports = ptypes.map(|ptype| {
        let bits = end * 64..end * 64 + sizes.get(&ptype)?;
        end = bits.end.div_ceil(64);
        Some(Port { ptype, bits })
    });
    let ports = ports.collect::<Option<_>>()?;
    Some((ports, end))
}

impl CheckPlans {
    /// Compile the checks of all gadget types of `library`.
    ///
    /// # Errors
    /// Returns an error if a gadget type is malformed.
    pub fn new(library: &JitLibrary) -> Result<Self> {
        let bases = library.port_types.iter().filter_map(|port| Some((port.base.as_ref()?, port)));
        let sizes = bases.map(|(base, port)| (base.ptype, port.stabilizers.len())).collect();
        let mut types = HashMap::new();
        for gadget_type in &library.gadget_types {
            let gtype = gadget_type.base.as_ref().map_or(0, |base| base.gtype);
            if types.insert(gtype, Plan::new(gadget_type, &sizes)?).is_some() {
                return Err(JitSampleError::Invalid(format!("duplicate gadget type {gtype}")));
            }
        }
        Ok(Self { types })
    }

    /// Find the finished checks that fire in a gadget of type `gtype` with these `measurements`, packed 64 per word with the first
    /// in the least significant bit. Returns their indices in ascending order.
    ///
    /// `inputs` are the values for the input ports in order, and `outputs` receives those for the output ports.
    ///
    /// # Errors
    /// Returns an error if the type is unknown, or if the measurements or the inputs do not fit it. `outputs` is then unchanged.
    pub fn evaluate<'a>(
        &self,
        gtype: u64,
        measurements: &[u64],
        inputs: &[&StabilizerValues],
        outputs: &mut Vec<StabilizerValues>,
        scratch: &'a mut CheckScratch,
    ) -> Result<&'a [usize]> {
        let plan = self
            .types
            .get(&gtype)
            .ok_or_else(|| JitSampleError::Invalid(format!("unknown gadget type {gtype}")))?;
        let invalid = |message: &str| Err(JitSampleError::Invalid(format!("{}: {message}", plan.name)));
        if measurements.len() != plan.measurements.div_ceil(64) {
            return invalid("wrong number of measurements");
        }
        let given = inputs.iter().map(|input| (input.ptype, input.words.len()));
        if !given.eq(plan.inputs.iter().map(|port| (port.ptype, port.words().len()))) {
            return invalid("the values are not those of its input ports");
        }
        let CheckScratch { state, fired } = scratch;
        state.clone_from(&plan.flips);
        state.extend_from_slice(measurements);
        state.extend(inputs.iter().flat_map(|input| &input.words));
        plan.map.apply(state);
        outputs.resize_with(plan.outputs.len(), StabilizerValues::default);
        for (port, output) in plan.outputs.iter().zip(outputs) {
            output.ptype = port.ptype;
            output.words.clear();
            output.words.extend_from_slice(&state[port.words()]);
        }
        fired.clear();
        for (index, &word) in state[..plan.finished_words].iter().enumerate() {
            let mut rest = word;
            while rest != 0 {
                fired.push(index * 64 + rest.trailing_zeros() as usize);
                rest &= rest - 1;
            }
        }
        Ok(fired)
    }
}

impl Plan {
    fn new(gadget_type: &JitGadgetType, sizes: &HashMap<u64, usize>) -> Result<Self> {
        let base = gadget_type
            .base
            .as_ref()
            .ok_or_else(|| JitSampleError::Invalid("gadget type without base".into()))?;
        let invalid =
            |message: &str| JitSampleError::Invalid(format!("gadget type {} ({}): {message}", base.gtype, base.name));
        let finished_words = gadget_type.finished_checks.len().div_ceil(64);
        let unknown = || invalid("unknown port type");
        let (outputs, words) =
            ports(base.outputs.iter().map(|port| port.ptype), sizes, finished_words).ok_or_else(unknown)?;
        let first_input = words + base.measurements.len().div_ceil(64);
        let (inputs, _) = ports(base.inputs.iter().map(|port| port.ptype), sizes, first_input).ok_or_else(unknown)?;
        let positions: Vec<usize> = outputs.iter().flat_map(|port| port.bits.clone()).collect();
        if positions.len() != gadget_type.unfinished_checks.len() {
            return Err(invalid("unfinished checks do not match output stabilizers"));
        }
        let (mut terms, mut flips) = (vec![], vec![0; words]);
        let mut add = |position: usize, check: &Check| -> Result<()> {
            let is_flipped = check.base.as_ref().is_some_and(|base| base.naturally_flipped);
            flips[position / 64] |= u64::from(is_flipped) << (position % 64);
            for measurement in &check.measurements {
                let index = usize::try_from(measurement.measurement_index).unwrap_or(usize::MAX);
                if let Some(port) = measurement.input_port {
                    let port = usize::try_from(port).ok().and_then(|port| inputs.get(port));
                    let source = port.and_then(|port| port.bits.clone().nth(index));
                    let source = source.ok_or_else(|| invalid("check refers to a missing input stabilizer"))?;
                    terms.push((position, source));
                } else if index < base.measurements.len() {
                    terms.push((position, words * 64 + index));
                } else {
                    return Err(invalid("check refers to a missing measurement"));
                }
            }
            Ok(())
        };
        for (position, check) in gadget_type.finished_checks.iter().enumerate() {
            add(position, check)?;
        }
        for (&position, check) in positions.iter().zip(&gadget_type.unfinished_checks) {
            add(position, check)?;
        }
        let mut map = BitMap::default();
        map.then(terms);
        Ok(Self {
            name: base.name.clone(),
            measurements: base.measurements.len(),
            map,
            flips,
            finished_words,
            inputs,
            outputs,
        })
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/sampler_checks_test.rs"]
mod tests;
