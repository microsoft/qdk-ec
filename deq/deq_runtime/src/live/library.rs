//! Compiled gadgets, and what a machine has to know about them.

use super::{Result, invalid};
use crate::jit::JitLibrary;
use crate::jit::sampler::ports::PortSampler;
use crate::misc::clock::Cycle;
use hashbrown::HashMap;
use std::ops::Range;

/// A gadget of a [`GadgetLibrary`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GadgetId(u32);

impl GadgetId {
    /// No gadget of any library.
    pub(super) const NONE: Self = Self(u32::MAX);

    /// The gadgets of a library have the numbers from 0 on, in the order of their types.
    #[must_use]
    pub fn number(self) -> usize {
        self.0 as usize
    }
}

/// Compiled gadgets with their timing. Threads share one library, or have equal copies near their cores.
///
/// Without a description, a gadget takes one cycle, all of its outcomes are there at the end of it, and its qubits are those
/// of its input ports or of its output ports, whichever are more, in the order of these ports.
pub struct GadgetLibrary {
    pub(super) sampler: PortSampler,
    gadgets: Vec<Gadget>,
    names: HashMap<String, GadgetId>,
    /// By port type: the gadgets with which a patch can wait, the longest first.
    idle: HashMap<u64, Vec<GadgetId>>,
}

pub(super) struct Gadget {
    pub(super) name: String,
    pub(super) gtype: u64,
    /// Port types. The first qubits have the input ports.
    pub(super) inputs: Vec<u64>,
    pub(super) outputs: Vec<u64>,
    /// The qubit of every output port.
    pub(super) kept: Vec<usize>,
    pub(super) cycles: Cycle,
    /// The cycles at the end of which there are outcomes, and the last one in any case.
    pub(super) rounds: Vec<Round>,
    pub(super) measurements: usize,
    pub(super) readouts: usize,
}

/// Outcomes that arrive together.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Round {
    /// After so many cycles.
    pub(super) end: Cycle,
    pub(super) outcomes: Range<usize>,
}

impl Gadget {
    pub(super) fn qubits(&self) -> usize {
        self.inputs.len().max(self.outputs.len())
    }

    fn describe(&mut self, outcomes: &[usize], kept: &[usize]) -> Result<()> {
        let error = |message: &str| invalid(format!("{}: {message}", self.name));
        if outcomes.iter().sum::<usize>() != self.measurements {
            return error("the outcomes of its cycles are not as many as its measurements");
        }
        if kept.len() != self.outputs.len() {
            return error("every output port needs a qubit");
        }
        let is_wrong = |(port, qubit): (usize, &usize)| *qubit >= self.qubits() || kept[..port].contains(qubit);
        if kept.iter().enumerate().any(is_wrong) {
            return error("the output ports need different qubits of the gadget");
        }
        let (mut first, mut rounds) = (0, vec![]);
        for (end, &count) in (1..).zip(outcomes) {
            if count > 0 || end == outcomes.len() {
                rounds.push(Round {
                    end: end as Cycle,
                    outcomes: first..first + count,
                });
            }
            first += count;
        }
        if rounds.is_empty() {
            rounds.push(Round { end: 0, outcomes: 0..0 });
        }
        self.cycles = outcomes.len() as Cycle;
        self.rounds = rounds;
        self.kept = kept.to_vec();
        Ok(())
    }
}

impl GadgetLibrary {
    /// Compile the gadget types of `library`. All random numbers follow from `seed`.
    ///
    /// # Errors
    /// Returns an error if a gadget type is malformed or two share a name.
    pub fn new(library: &JitLibrary, seed: u64) -> Result<Self> {
        let sampler = PortSampler::new(library, seed)?;
        let (mut gadgets, mut names) = (vec![], HashMap::new());
        for (number, base) in (0..).zip(
            library
                .gadget_types
                .iter()
                .filter_map(|gadget_type| gadget_type.base.as_ref()),
        ) {
            if names.insert(base.name.clone(), GadgetId(number)).is_some() {
                return invalid(format!("several gadget types are named {}", base.name));
            }
            let mut gadget = Gadget {
                name: base.name.clone(),
                gtype: base.gtype,
                inputs: base.inputs.iter().map(|port| port.ptype).collect(),
                outputs: base.outputs.iter().map(|port| port.ptype).collect(),
                kept: vec![],
                cycles: 0,
                rounds: vec![],
                measurements: base.measurements.len(),
                readouts: base.readouts.len(),
            };
            let kept: Vec<usize> = (0..gadget.outputs.len()).collect();
            gadget.describe(&[gadget.measurements], &kept)?;
            gadgets.push(gadget);
        }
        Ok(Self {
            sampler,
            gadgets,
            names,
            idle: HashMap::new(),
        })
    }

    /// Say how long a gadget takes, and where its patches stay.
    ///
    /// `outcomes` has the number of outcomes that arrive at the end of each of its cycles, in the order of its measurements. It is
    /// empty for a gadget that takes no time, which then cannot have any. `kept` has for every output port the position of its
    /// qubit among those of the gadget; for example, `[0, 2]` if the second of three qubits is measured.
    ///
    /// # Errors
    /// Returns an error if there is no such gadget or this does not fit it.
    pub fn describe(&mut self, gadget: &str, outcomes: &[usize], kept: &[usize]) -> Result<()> {
        let id = self.gadget(gadget)?;
        self.gadgets[id.number()].describe(outcomes, kept)?;
        self.order_idle();
        Ok(())
    }

    /// Let patches that nobody has anything to do for go through this gadget. Of several gadgets for the same type of port, the
    /// longest that fits is taken first.
    ///
    /// Without such a gadget, a patch that waits has no errors, which no hardware could do.
    ///
    /// # Errors
    /// Returns an error if there is no such gadget, or if it does more than to keep a patch for some cycles.
    pub fn idle_with(&mut self, gadget: &str) -> Result<()> {
        let id = self.gadget(gadget)?;
        let Gadget { inputs, outputs, .. } = &self.gadgets[id.number()];
        let (&[ptype], &[output]) = (&inputs[..], &outputs[..]) else {
            return invalid(format!("{gadget} cannot idle, as it does not act on a single patch"));
        };
        if ptype != output || self.gadgets[id.number()].readouts > 0 {
            return invalid(format!("{gadget} cannot idle, as it does not keep its patch"));
        }
        let all = self.idle.entry(ptype).or_default();
        if !all.contains(&id) {
            all.push(id);
        }
        self.order_idle();
        Ok(())
    }

    /// The gadget with this name.
    ///
    /// # Errors
    /// Returns an error if there is none.
    pub fn gadget(&self, name: &str) -> Result<GadgetId> {
        let id = self.names.get(name).copied();
        id.map_or_else(|| invalid(format!("no gadget named {name}")), Ok)
    }

    /// The name of a gadget.
    ///
    /// # Panics
    /// Panics if the gadget is from a library with more gadgets.
    #[must_use]
    pub fn name(&self, gadget: GadgetId) -> &str {
        &self.gadgets[gadget.number()].name
    }

    /// The type of a gadget in the library that was compiled, for example for [`crate::jit::sampler::checks::CheckPlans`].
    ///
    /// # Panics
    /// Panics if the gadget is from a library with more gadgets.
    #[must_use]
    pub fn gadget_type(&self, gadget: GadgetId) -> u64 {
        self.gadgets[gadget.number()].gtype
    }

    pub(super) fn get(&self, gadget: GadgetId) -> Option<&Gadget> {
        self.gadgets.get(gadget.number())
    }

    fn order_idle(&mut self) {
        for all in self.idle.values_mut() {
            all.sort_by_key(|id| (std::cmp::Reverse(self.gadgets[id.number()].cycles), id.0));
        }
    }

    /// The gadgets with which a patch in a port of this type waits for `cycles`, or for as many of them as possible, each with the
    /// number of times in a row.
    pub(super) fn idling(&self, ptype: u64, mut cycles: Cycle) -> impl Iterator<Item = (GadgetId, u64)> {
        let all = self.idle.get(&ptype).map_or(&[][..], Vec::as_slice);
        all.iter().filter_map(move |&id| {
            let count = cycles.checked_div(self.gadgets[id.number()].cycles)?;
            cycles -= count * self.gadgets[id.number()].cycles;
            (count > 0).then_some((id, count))
        })
    }
}

#[cfg(test)]
#[path = "../../tests/unit/live_library_test.rs"]
mod tests;
