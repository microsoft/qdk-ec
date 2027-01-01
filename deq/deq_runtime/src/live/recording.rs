//! Keep what a live program did, to decode it again later.

use super::library::GadgetLibrary;
use super::operation::Placed;
use super::outcomes::Outcomes;
use super::{Result, invalid};
use crate::bin;
use crate::jit::{JitInstruction, JitLibrary};
use crate::misc::bit_vector::bit_vector_len;
use crate::misc::clock::Cycle;
use crate::misc::timing_metadata::timing_metadata;
use hashbrown::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;

/// The operations of a live program and their outcomes, which [`Self::export`] turns into a written program with a sample.
///
/// A live run cannot be repeated exactly, as the program decides by the time at which answers reach it. Its recording always
/// gives the same work to a decoder, for example to compare the speed of several ones with `deq simulate timing`.
#[derive(Clone)]
pub struct Recording {
    library: Arc<GadgetLibrary>,
    /// With the outcomes, and which of them were lost.
    operations: Vec<(Placed, Vec<u64>, Vec<u64>)>,
}

/// A live run as a written program, from [`Recording::export`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct RecordedRun {
    pub program: JitLibrary,
    /// The outcomes, in the format `b8` of Stim.
    pub samples: Vec<u8>,
    /// Which of them were lost, in the same format.
    pub losses: Vec<u8>,
}

impl Recording {
    /// A recording of gadgets of `library`, without any operation yet.
    #[must_use]
    pub fn new(library: Arc<GadgetLibrary>) -> Self {
        Self {
            library,
            operations: vec![],
        }
    }

    /// Add an operation with all of its outcomes, in any order.
    ///
    /// Leave out what the decoder should not see, like failed attempts to prepare a state: it would wait for the next gadget of
    /// their patches.
    pub fn add(&mut self, placed: &Placed, words: &[u64], lost: &[u64]) {
        self.operations.push((placed.clone(), words.to_vec(), lost.to_vec()));
    }

    /// Add an operation of a [`super::Machine`], and the idle gadgets that were inserted before it.
    pub fn add_outcomes(&mut self, outcomes: &Outcomes) {
        for outcomes in outcomes.all() {
            self.add(&outcomes.placed, &outcomes.words, &outcomes.lost);
        }
    }

    /// The program that was recorded, with the gadget types of `jit`, and its outcomes.
    ///
    /// Written to files, `deq simulate timing` decodes them at the pace of the recording if a cycle takes as long as `cycle`. The
    /// outcomes of a gadget then arrive together after its last cycle. The program has no assertions, so nobody can tell from it
    /// whether the decoder is right. If it can lose qubits, `deq simulate timing` needs the losses, too.
    ///
    /// # Errors
    /// Returns an error if an operation is missing whose patch another one has taken, if an operation was added twice, or if the
    /// program takes longer than 292 years.
    pub fn export(&self, jit: &JitLibrary, cycle: Duration) -> Result<RecordedRun> {
        let mut program = Vec::with_capacity(self.operations.len());
        let (mut samples, mut losses) = (Samples::default(), Samples::default());
        for index in self.order()? {
            let (placed, words, lost) = &self.operations[index];
            let Some(gadget) = self.library.get(placed.gadget) else {
                return invalid("the gadget is from another library");
            };
            let (Some(start), Some(end)) = (nanoseconds(placed.cycles.start, cycle), nanoseconds(placed.cycles.end, cycle))
            else {
                return invalid("the recording is too long");
            };
            samples.push(words, gadget.measurements);
            losses.push(lost, gadget.measurements);
            let connectors = placed.inputs.iter().map(|&(gid, port)| bin::gadget::Connector { gid, port });
            program.push(JitInstruction {
                gadget: Some(bin::Gadget {
                    gid: placed.id,
                    gtype: gadget.gtype,
                    connectors: connectors.collect(),
                    metadata: Some(timing_metadata(start, end - start)),
                    ..Default::default()
                }),
                ..Default::default()
            });
        }
        Ok(RecordedRun {
            program: JitLibrary { program, ..jit.clone() },
            samples: samples.bytes,
            losses: losses.bytes,
        })
    }

    /// All operations by their last cycle, and after those whose patches they have taken, which can end in the same cycle.
    fn order(&self) -> Result<Vec<usize>> {
        let mut indices = HashMap::new();
        for (index, (placed, ..)) in self.operations.iter().enumerate() {
            if indices.insert(placed.id, index).is_some() {
                return invalid(format!("operation {} was recorded twice", placed.id));
            }
        }
        let mut by_end: Vec<usize> = (0..self.operations.len()).collect();
        by_end.sort_by_key(|&index| (self.operations[index].0.cycles.end, self.operations[index].0.id));
        let (mut order, mut is_done) = (Vec::with_capacity(by_end.len()), HashSet::new());
        for index in by_end {
            let mut waiting = vec![index];
            while let Some(&index) = waiting.last() {
                let placed = &self.operations[index].0;
                let missing = placed.inputs.iter().find(|(from, _)| !is_done.contains(from));
                if let Some((from, _)) = missing {
                    let Some(&index) = indices.get(from) else {
                        let id = placed.id;
                        return invalid(format!("operation {from} is missing, whose patch operation {id} has taken"));
                    };
                    waiting.push(index);
                    continue;
                }
                waiting.pop();
                if is_done.insert(placed.id) {
                    order.push(index);
                }
            }
        }
        Ok(order)
    }
}

/// The time at which a cycle begins, if it fits what programs can have.
fn nanoseconds(cycle: Cycle, length: Duration) -> Option<u64> {
    let all = length.as_nanos().checked_mul(u128::from(cycle))?;
    i64::try_from(all).ok().map(i64::cast_unsigned)
}

/// Bits that are packed without gaps, the first one into the least significant bit of a byte.
#[derive(Default)]
struct Samples {
    bytes: Vec<u8>,
    size: usize,
}

impl Samples {
    /// Missing words are 0.
    fn push(&mut self, words: &[u64], count: usize) {
        self.bytes.resize(bit_vector_len((self.size + count) as u64), 0);
        for index in 0..count {
            let bit = words.get(index / 64).map_or(0, |word| word >> (index % 64) & 1);
            self.bytes[self.size / 8] |= (bit as u8) << (self.size % 8);
            self.size += 1;
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/live_recording_test.rs"]
mod tests;
