//! What the thread of a partition does with operations that have their place: it samples them, those first that begin first, and
//! holds their outcomes back until their cycles are over.

use super::library::{Gadget, GadgetLibrary, Round};
use super::operation::{Operation, Place, Placed, Qubit};
use super::{LiveError, Result, invalid};
use crate::jit::sampler::ports::{Buffers, Patch};
use crate::jit::sampler::session::Applied;
use crate::misc::clock::{Clock, Cycle};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

/// The patch on a qubit, for whichever thread samples the next operation on it.
#[repr(align(128))]
#[derive(Debug, Default)]
struct Slot {
    /// The last operation that is sampled. Only the next one uses the slot, and it writes this last.
    last: AtomicU64,
    /// Never contended, as its user is known.
    patch: Mutex<Option<Patch>>,
}

/// What all partitions of a machine share.
#[derive(Debug)]
pub(super) struct Patches {
    slots: Box<[Slot]>,
    /// Why a partition has stopped, so that others may wait for its patches in vain.
    failure: OnceLock<String>,
}

impl Patches {
    pub(super) fn new(qubits: usize) -> Arc<Self> {
        Arc::new(Self {
            slots: (0..qubits).map(|_| Slot::default()).collect(),
            failure: OnceLock::new(),
        })
    }

    pub(super) fn total(&self) -> usize {
        self.slots.len()
    }

    /// Returns an error if the machine has stopped.
    pub(super) fn check(&self) -> Result<()> {
        let reason = self.failure.get();
        reason.map_or(Ok(()), |reason| Err(LiveError::Stopped(reason.clone())))
    }

    /// Why the machine has stopped, for someone who waits in vain.
    pub(super) fn reason(&self) -> LiveError {
        let reason = self.failure.get().map_or("it was told to", String::as_str);
        LiveError::Stopped(reason.into())
    }

    /// Stop the machine. Only the first reason counts.
    pub(super) fn fail(&self, reason: impl Into<String>) {
        let _ = self.failure.set(reason.into());
    }

    fn slot(&self, qubit: Qubit) -> &Slot {
        &self.slots[qubit.index()]
    }
}

impl Slot {
    fn take(&self) -> Option<Patch> {
        self.patch.lock().unwrap().take()
    }
}

/// Sees every operation as it is sampled, for statistics, recordings and tests.
///
/// It sees outcomes before they are due, and true values that no hardware has. Nothing that the program does may depend on them.
#[allow(unused_variables, reason = "by default, it ignores what it sees")]
pub trait Observer {
    /// The operation is about to be sampled, on the patches `inputs`.
    fn before(&mut self, placed: &Placed, inputs: &[Patch]) {}

    /// The operation is sampled.
    fn after(&mut self, placed: &Placed, applied: &Applied<'_>) {}
}

impl Observer for () {}

/// Outcomes that are due.
#[derive(Clone, Debug)]
pub struct Delivery<'a> {
    pub placed: &'a Placed,
    /// All outcomes of the operation that are due, 64 per word with the first in the least significant bit. Later ones are 0.
    pub words: &'a [u64],
    /// Which of them belong to lost atoms, in the same way.
    pub lost: &'a [u64],
    /// Those that were not due before. Each outcome is new once, and an operation without outcomes has one delivery.
    pub new: Range<usize>,
    /// For how long the new ones had been due when they were sampled.
    pub late: Duration,
    /// Whether the last cycle of the operation is over.
    pub is_complete: bool,
    /// For how long the first outcomes of the operation had been due, which were late for the longest time.
    pub(super) latest: Duration,
    /// For an idle gadget that was inserted, the operation that it was for.
    pub(super) before: u64,
}

/// What [`super::Partition::receive`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Received {
    /// How many cycles were over. A program that needs to know this does not have to read the clock again.
    pub over: Cycle,
    pub deliveries: usize,
}

/// An operation on its way, or a run of idle gadgets, which takes as much memory as one.
pub(super) struct Record {
    pub(super) placed: Placed,
    /// How many more times the same idle gadget follows. Each of them gets a record when the one before it is sampled.
    repeats: u64,
    /// The operation that an idle gadget is for.
    pub(super) before: u64,
    /// The operation before it on every qubit, or 0.
    pub(super) after: Vec<u64>,
    pub(super) readouts: Vec<Option<bool>>,
    /// What is sampled, and what of it is due; the latter only if there is a difference.
    words: [Vec<u64>; 2],
    lost: [Vec<u64>; 2],
    has_loss: bool,
    /// The next round to deliver.
    round: usize,
    /// How much later than its first cycle it was sampled.
    late: Duration,
}

impl Record {
    pub(super) fn new() -> Self {
        Self {
            placed: Placed::new(),
            repeats: 0,
            before: 0,
            after: vec![],
            readouts: vec![],
            words: [vec![], vec![]],
            lost: [vec![], vec![]],
            has_loss: false,
            round: 0,
            late: Duration::ZERO,
        }
    }

    /// Give it an operation that fits and begins with `start`, on a machine with `total` qubits. `places` has those of the qubits
    /// of the operation and is brought up to date. An idle gadget that is inserted comes `idles` times in a row.
    pub(super) fn fill(
        &mut self,
        operation: &Operation<'_>,
        start: Cycle,
        library: &GadgetLibrary,
        places: &mut [Place],
        total: usize,
        idles: Option<u64>,
    ) {
        self.after.clear();
        self.after.extend(places.iter().map(|place| place.last));
        self.readouts.clear();
        self.readouts.extend_from_slice(operation.readouts);
        self.placed.place(operation, start, library, places, total as u64);
        self.placed.is_inserted = idles.is_some();
        self.repeats = 0;
        if let Some(count) = idles {
            self.repeats = count - 1;
            places[0].repeat(&self.placed, self.repeats, total as u64);
        }
    }

    /// Become the idle gadget after `last`, on a machine with `total` qubits.
    fn follow(&mut self, last: &Self, total: usize) {
        let Placed { qubits, inputs, .. } = &last.placed;
        self.placed.qubits.clone_from(qubits);
        self.placed.inputs.clone_from(inputs);
        self.placed = Placed {
            qubits: std::mem::take(&mut self.placed.qubits),
            inputs: std::mem::take(&mut self.placed.inputs),
            cycles: last.placed.cycles.clone(),
            ..last.placed
        };
        self.placed.advance(1, total as u64);
        (self.repeats, self.before) = (last.repeats - 1, last.before);
        self.after.clear();
        self.after.push(last.placed.id);
        self.readouts.clear();
    }

    /// How many gadgets this is.
    pub(super) fn gadgets(&self) -> u64 {
        1 + self.repeats
    }

    /// State the logical readouts, unless they are already.
    pub(super) fn state(&mut self, library: &GadgetLibrary, readouts: Vec<Option<bool>>) -> Result<()> {
        let gadget = library.get(self.placed.gadget).expect("a gadget that has a place");
        if readouts.len() != gadget.readouts {
            let (has, given, name) = (gadget.readouts, readouts.len(), &gadget.name);
            return invalid(format!(
                "the tester states {given} values for the {has} logical readouts of {name}"
            ));
        }
        if self.readouts.is_empty() {
            self.readouts = readouts;
        }
        Ok(())
    }
}

/// Copy the bits of `range` from the first to the second. Bits of the first word before the range are already there.
fn reveal([all, due]: &mut [Vec<u64>; 2], range: &Range<usize>) {
    for word in range.start / 64..range.end.div_ceil(64).min(all.len()) {
        let count = (range.end - 64 * word).min(64);
        due[word] = all[word] & (u64::MAX >> (64 - count));
    }
}

/// First by cycle, then in the order of the program. The last number is the place of the record.
type Entry = Reverse<(Cycle, u64, usize)>;

pub(super) struct Work {
    patches: Arc<Patches>,
    records: Vec<Record>,
    vacant: Vec<usize>,
    /// How many operations there have been, and where the last one is.
    count: u64,
    last: usize,
    /// By qubit, the operations that are not sampled, in the order of the program: their number, and the place of their record.
    lines: Vec<VecDeque<(u64, usize)>>,
    /// Operations to sample, by their first cycle. Only those that come next on all of their qubits, so at most one for each qubit.
    queue: BinaryHeap<Entry>,
    /// Those at the front of the queue that wait for another partition.
    waiting: Vec<Entry>,
    /// Runs of idle gadgets that come next on their qubit, by the next gadget to sample.
    runs: Vec<(u64, usize)>,
    /// How many idle gadgets have a record, and how many of them are sampled.
    idles: usize,
    sampled_idles: usize,
    /// Sampled operations, by the end of their next round.
    due: BinaryHeap<Entry>,
    buffers: Buffers,
    inputs: Vec<Patch>,
    outputs: Vec<Patch>,
}

impl Work {
    pub(super) fn new(patches: Arc<Patches>) -> Self {
        Self {
            lines: vec![VecDeque::new(); patches.total()],
            patches,
            records: vec![],
            vacant: vec![],
            count: 0,
            last: 0,
            queue: BinaryHeap::new(),
            waiting: vec![],
            runs: vec![],
            idles: 0,
            sampled_idles: 0,
            due: BinaryHeap::new(),
            buffers: Buffers::default(),
            inputs: vec![],
            outputs: vec![],
        }
    }

    /// Runs of idle gadgets are not sampled more than so many cycles before they begin, as they can be as long as anyone likes.
    pub(super) const AHEAD: Cycle = 256;

    /// How many operations are not delivered completely, without inserted idle gadgets.
    pub(super) fn len(&self) -> usize {
        self.records.len() - self.vacant.len() - self.idles
    }

    /// Add an operation; see [`Record::fill`].
    pub(super) fn add(
        &mut self,
        operation: &Operation<'_>,
        start: Cycle,
        library: &GadgetLibrary,
        places: &mut [Place],
        idles: Option<u64>,
    ) {
        let (index, total) = (self.vacancy(), self.patches.total());
        self.records[index].fill(operation, start, library, places, total, idles);
        self.enqueue(index);
    }

    /// Add an operation with a record that was filled somewhere else.
    pub(super) fn insert(&mut self, record: Record) {
        let index = self.vacancy();
        self.records[index] = record;
        self.enqueue(index);
    }

    /// The place of a record that nobody uses.
    fn vacancy(&mut self) -> usize {
        self.vacant.pop().unwrap_or_else(|| {
            self.records.push(Record::new());
            self.records.len() - 1
        })
    }

    fn enqueue(&mut self, index: usize) {
        self.count += 1;
        self.last = index;
        let placed = &self.records[index].placed;
        self.idles += usize::from(placed.is_inserted);
        for qubit in &placed.qubits {
            self.lines[qubit.index()].push_back((self.count, index));
        }
        self.release(self.count, index);
    }

    /// Make an operation a candidate, if it comes next on all of its qubits.
    fn release(&mut self, count: u64, index: usize) {
        let placed = &self.records[index].placed;
        let is_next = |qubit: &Qubit| self.lines[qubit.index()].front() == Some(&(count, index));
        if !placed.qubits.iter().all(is_next) {
            return;
        }
        if placed.is_inserted {
            self.runs.push((count, index));
        } else {
            self.queue.push(Reverse((placed.cycles.start, count, index)));
        }
    }

    /// An operation is sampled, so others come next on its qubits.
    fn advance(&mut self, index: usize) {
        for position in 0..self.records[index].placed.qubits.len() {
            let line = &mut self.lines[self.records[index].placed.qubits[position].index()];
            line.pop_front();
            if let Some(&(count, next)) = line.front() {
                self.release(count, next);
            }
        }
    }

    /// The operation that was added last.
    pub(super) fn last(&self) -> &Placed {
        &self.records[self.last].placed
    }

    /// Everything that is not delivered completely, with every gadget of a run.
    #[cfg(test)]
    pub(super) fn placed(&self) -> impl Iterator<Item = Placed> {
        let records = self.records.iter().enumerate();
        let used = records.filter(|(index, _)| !self.vacant.contains(index));
        used.flat_map(|(_, record)| {
            (0..record.gadgets()).map(|index| {
                let mut placed = record.placed.clone();
                if index > 0 {
                    placed.advance(index, self.patches.total() as u64);
                }
                placed
            })
        })
    }

    #[cfg(test)]
    pub(super) fn capacity(&self) -> usize {
        self.records.len()
    }

    /// Among how many operations and runs it has to look for the next one.
    #[cfg(test)]
    pub(super) fn candidates(&self) -> usize {
        self.queue.len() + self.waiting.len() + self.runs.len()
    }

    fn is_ready(&self, index: usize) -> bool {
        let Record { placed, after, .. } = &self.records[index];
        let mut qubits = placed.qubits.iter().zip(after);
        qubits.all(|(&qubit, &after)| self.patches.slot(qubit).last.load(Ordering::Acquire) == after)
    }

    /// The operation that begins first among those whose patches are there, if it begins by the cycle `last`.
    fn next(&mut self, clock: &Clock, last: Cycle) -> Option<Entry> {
        let run = self.next_run(clock, last);
        // To catch up with a patch that was forgotten for long should not delay what begins now.
        let limit = run.map_or(last, |(position, over)| {
            over.max(self.start_of(self.runs[position].1)).min(last)
        });
        let is_in_time = |&Reverse((start, ..)): &Entry| start <= limit;
        let mut waiting = self.waiting.iter();
        if let Some(position) = waiting.position(|entry| is_in_time(entry) && self.is_ready(entry.0.2)) {
            return Some(self.waiting.remove(position));
        }
        while self.queue.peek().is_some_and(is_in_time) {
            let entry = self.queue.pop()?;
            if self.is_ready(entry.0.2) {
                return Some(entry);
            }
            self.waiting.push(entry);
        }
        let (count, index) = self.runs.swap_remove(run?.0);
        Some(Reverse((self.start_of(index), count, index)))
    }

    fn start_of(&self, index: usize) -> Cycle {
        self.records[index].placed.cycles.start
    }

    /// The run with the gadget that begins first, by the cycle `last`, if it is time for it and its patch is there. Returns how many
    /// cycles are over, too.
    fn next_run(&self, clock: &Clock, last: Cycle) -> Option<(usize, Cycle)> {
        // So many can have to wait for their cycle. If there are more, nobody has taken their outcomes.
        if self.runs.is_empty() || self.sampled_idles as u64 >= Self::AHEAD * (self.patches.total() as u64 + 1) {
            return None;
        }
        let over = clock.now();
        let can_go = |&(start, position): &(Cycle, usize)| {
            start <= over.saturating_add(Self::AHEAD).min(last) && self.is_ready(self.runs[position].1)
        };
        let runs = self.runs.iter().enumerate();
        let starts = runs.map(|(position, run)| (self.start_of(run.1), position));
        starts.filter(can_go).min().map(|(_, position)| (position, over))
    }

    pub(super) fn has_unsampled(&self) -> bool {
        !(self.queue.is_empty() && self.waiting.is_empty() && self.runs.is_empty())
    }

    /// How many cycles have to be over before the next outcomes that are sampled can be delivered.
    pub(super) fn next_due(&self) -> Option<Cycle> {
        self.due.peek().map(|&Reverse((due, ..))| due)
    }

    pub(super) fn unsampled(&self) -> Option<Cycle> {
        let entries = self.waiting.iter().chain(self.queue.peek());
        let starts = entries.map(|&Reverse((start, ..))| start);
        starts.chain(self.runs.iter().map(|run| self.start_of(run.1))).min()
    }

    /// Sample the next operation, if there is one that begins by the cycle `last`.
    pub(super) fn sample(
        &mut self,
        library: &GadgetLibrary,
        clock: &Clock,
        last: Cycle,
        observer: &mut impl Observer,
    ) -> Result<bool> {
        let Some(Reverse((start, count, index))) = self.next(clock, last) else {
            return Ok(false);
        };
        let Record {
            placed,
            words,
            lost,
            has_loss,
            round,
            late,
            readouts,
            ..
        } = &mut self.records[index];
        let gadget = library.get(placed.gadget).expect("a gadget that has a place");
        self.inputs.clear();
        for (position, &qubit) in placed.qubits.iter().enumerate() {
            let patch = self.patches.slot(qubit).take();
            if position < gadget.inputs.len() {
                self.inputs.push(patch.expect("the patch that the last operation has left"));
            }
        }
        observer.before(placed, &self.inputs);
        let (position, buffers) = (placed.id - 1, &mut self.buffers);
        let applied = library
            .sampler
            .sample(gadget.gtype, position, &self.inputs, readouts, &mut self.outputs, buffers)?;
        observer.after(placed, &applied);
        // Most of the time nothing is lost, and then there is nothing to hide.
        *has_loss = applied.loss_words.iter().any(|&word| word != 0);
        for (all, sampled) in [(&mut *words, applied.words), (&mut *lost, applied.loss_words)] {
            all[0].clear();
            all[0].extend_from_slice(sampled);
            all[1].clear();
            if gadget.rounds.len() != 1 {
                all[1].resize(sampled.len(), 0);
            }
        }
        for (&qubit, patch) in gadget.kept.iter().zip(self.outputs.drain(..)) {
            *self.patches.slot(placed.qubits[qubit]).patch.lock().unwrap() = Some(patch);
        }
        for &qubit in &placed.qubits {
            self.patches.slot(qubit).last.store(placed.id, Ordering::Release);
        }
        (*round, *late) = (0, clock.late(start));
        self.due.push(Reverse((start + gadget.rounds[0].end, count, index)));
        self.sampled_idles += usize::from(self.records[index].placed.is_inserted);
        if self.records[index].repeats > 0 {
            let next = self.vacancy();
            let mut record = std::mem::replace(&mut self.records[next], Record::new());
            record.follow(&self.records[index], self.patches.total());
            self.lines[record.placed.qubits[0].index()][0] = (count, next);
            self.records[next] = record;
            self.idles += 1;
            // With the same count, as it still comes before the operation that it is for.
            self.runs.push((count, next));
        } else {
            self.advance(index);
        }
        Ok(true)
    }

    /// Pass on all sampled outcomes whose cycle is over, in the order of the cycles.
    pub(super) fn deliver(
        &mut self,
        library: &GadgetLibrary,
        clock: &Clock,
        mut each: impl FnMut(&Delivery<'_>),
    ) -> Received {
        let (over, mut deliveries) = (clock.now(), 0);
        while let Some(mut front) = self.due.peek_mut() {
            let Reverse((due, _, index)) = *front;
            if due > over {
                break;
            }
            deliveries += 1;
            let record = &mut self.records[index];
            let gadget: &Gadget = library.get(record.placed.gadget).expect("a gadget that has a place");
            let round = &gadget.rounds[record.round];
            let is_partial = gadget.rounds.len() != 1;
            if is_partial {
                reveal(&mut record.words, &round.outcomes);
                if record.has_loss {
                    reveal(&mut record.lost, &round.outcomes);
                }
            }
            record.round += 1;
            let next = gadget.rounds.get(record.round);
            let late = |round: &Round| record.late.saturating_sub(clock.duration(round.end));
            each(&Delivery {
                placed: &record.placed,
                words: &record.words[usize::from(is_partial)],
                lost: &record.lost[usize::from(is_partial)],
                new: round.outcomes.clone(),
                late: late(round),
                is_complete: next.is_none(),
                latest: late(&gadget.rounds[0]),
                before: record.before,
            });
            if let Some(next) = next {
                front.0.0 = record.placed.cycles.start + next.end;
            } else {
                std::collections::binary_heap::PeekMut::pop(front);
                let is_idle = usize::from(record.placed.is_inserted);
                self.idles -= is_idle;
                self.sampled_idles -= is_idle;
                self.vacant.push(index);
            }
        }
        Received { over, deliveries }
    }
}
