//! Gadgets on qubits: what a program asks for, and the place that it gets.

use super::library::{Gadget, GadgetId, GadgetLibrary};
use super::{LiveError, Result, invalid};
use crate::misc::clock::Cycle;
use std::ops::Range;

/// A place for a patch. The qubits of a machine have the numbers from 0 on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Qubit(pub u32);

impl Qubit {
    pub(super) fn index(self) -> usize {
        self.0 as usize
    }
}

/// A gadget that a program asks for.
#[derive(Clone, Debug)]
pub struct Operation<'a> {
    pub gadget: GadgetId,
    /// Those of its ports; see [`GadgetLibrary::describe`]. A patch on a qubit without an input port is discarded.
    pub qubits: &'a [Qubit],
    /// The cycle with which it begins; if `None`, the first one that has not begun and in which all its qubits are free.
    ///
    /// A cycle that is over already is allowed: its outcomes are late.
    pub start: Option<Cycle>,
    /// Which of the qubits counts the operation. The random numbers of an operation follow from this qubit and from the number of
    /// operations that it has counted before.
    pub home: usize,
    /// The true values of its logical readouts, or `None` for random ones. Either one for each readout, or nothing.
    ///
    /// A machine does not know the logical state, so somebody who does has to state the readouts that earlier ones determine.
    pub readouts: &'a [Option<bool>],
    /// Whatever the program wants to find again with the outcomes, for example the place of what it knows about the operation.
    pub tag: u64,
}

impl<'a> Operation<'a> {
    /// A gadget as soon as possible, counted by its first qubit, with random logical readouts.
    #[must_use]
    pub fn new(gadget: GadgetId, qubits: &'a [Qubit]) -> Self {
        Self {
            gadget,
            qubits,
            start: None,
            home: 0,
            readouts: &[],
            tag: 0,
        }
    }
}

/// An operation with its place in the program. Nothing can change it any more.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Placed {
    /// Never 0. Later operations on a machine with the same number of qubits do not have the same.
    pub id: u64,
    pub gadget: GadgetId,
    pub qubits: Vec<Qubit>,
    /// Where the patches in its input ports come from: the operation, and the output port of it.
    pub inputs: Vec<(u64, u64)>,
    pub cycles: Range<Cycle>,
    /// Cycles for which the patches in its input ports have waited without a gadget, and so without errors, in total.
    pub gap: Cycle,
    /// Nobody has asked for it: a patch has to idle while it waits. See [`GadgetLibrary::idle_with`].
    pub is_inserted: bool,
    /// That of the operation; 0 if it is inserted.
    pub tag: u64,
}

impl Place {
    /// Let the last operation take place so many more times.
    pub(super) fn repeat(&mut self, placed: &Placed, times: u64, total: u64) {
        self.free += times * (placed.cycles.end - placed.cycles.start);
        self.count += times;
        self.last += times * total;
    }
}

/// Where a program is on a qubit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Place {
    /// The first cycle that no operation takes.
    pub(super) free: Cycle,
    /// How many operations it has counted.
    count: u64,
    /// The last operation on it, or 0.
    pub(super) last: u64,
    /// The output port of that operation in which the patch is, and the type of this port.
    pub(super) patch: Option<(u64, u64)>,
}

/// The gadget of an operation, if the operation fits it on a machine with so many qubits.
fn gadget_of<'a>(operation: &Operation<'_>, library: &'a GadgetLibrary, total: usize) -> Result<&'a Gadget> {
    let Operation {
        qubits, home, readouts, ..
    } = operation;
    let Some(gadget) = library.get(operation.gadget) else {
        return invalid("the gadget is from another library");
    };
    let name = &gadget.name;
    if qubits.len() != gadget.qubits() {
        let (has, given) = (gadget.qubits(), qubits.len());
        return invalid(format!("{name} acts on {has} qubits and not on {given}"));
    }
    if *home >= qubits.len() {
        return invalid("the qubit that counts an operation has to be one of its own");
    }
    if !readouts.is_empty() && readouts.len() != gadget.readouts {
        let (has, given) = (gadget.readouts, readouts.len());
        return invalid(format!("{given} values for the {has} logical readouts of {name}"));
    }
    for (position, qubit) in qubits.iter().enumerate() {
        if qubit.index() >= total {
            return invalid(format!("the machine has no qubit {}", qubit.0));
        }
        if qubits[..position].contains(qubit) {
            return invalid(format!("qubit {} is given twice", qubit.0));
        }
    }
    Ok(gadget)
}

/// Gives an operation its place, and idle gadgets theirs before it. Has buffers that are used again.
#[derive(Default)]
pub(super) struct Placing {
    /// Of the qubits of the operation.
    places: Vec<Place>,
    start: Cycle,
    /// Idle gadgets to insert, each with the position of its qubit in the operation and the number of times in a row.
    idling: Vec<(usize, GadgetId, u64)>,
}

impl Placing {
    /// Find the place of an operation on a machine with `total` qubits, which are at these places. `next` returns the first cycle
    /// that has not begun.
    pub(super) fn find(
        &mut self,
        operation: &Operation<'_>,
        library: &GadgetLibrary,
        total: usize,
        place: impl Fn(Qubit) -> Result<Place>,
        next: impl FnOnce() -> Cycle,
    ) -> Result<()> {
        let gadget = gadget_of(operation, library, total)?;
        self.places.clear();
        for &qubit in operation.qubits {
            self.places.push(place(qubit)?);
        }
        self.start = start_of(operation, gadget, &self.places, next)?;
        self.idling.clear();
        for (position, (&ptype, place)) in gadget.inputs.iter().zip(&self.places).enumerate() {
            let gadgets = library.idling(ptype, self.start - place.free);
            self.idling.extend(gadgets.map(|(id, count)| (position, id, count)));
        }
        // No number of an operation can be too high.
        let most = u64::MAX / total as u64 - 1;
        let inserted = |position| self.idling.iter().filter(move |idle| idle.0 == position).map(|idle| idle.2);
        let mut counts = self.places.iter().enumerate();
        if counts.any(|(position, place)| inserted(position).fold(place.count, u64::saturating_add) >= most) {
            return invalid("there cannot be so many operations on a qubit");
        }
        Ok(())
    }

    /// Pass on the idle gadgets and then the operation itself, for which a place was found, to `add`. It gets each of them with
    /// its first cycle, the places of its qubits, which it has to bring up to date, and for an idle gadget how many of them follow
    /// each other. Returns the places of all qubits after that.
    pub(super) fn take(
        &mut self,
        operation: &Operation<'_>,
        mut add: impl FnMut(&Operation<'_>, Cycle, &mut [Place], Option<u64>),
    ) -> &[Place] {
        for &(position, id, count) in &self.idling {
            let place = &mut self.places[position..=position];
            let idle = Operation::new(id, &operation.qubits[position..=position]);
            add(&idle, place[0].free, place, Some(count));
        }
        add(operation, self.start, &mut self.places, None);
        &self.places
    }
}

/// The cycle with which an operation begins, if it fits what is on its qubits, which have these `places`. `next` returns the
/// first cycle that has not begun.
fn start_of(operation: &Operation<'_>, gadget: &Gadget, places: &[Place], next: impl FnOnce() -> Cycle) -> Result<Cycle> {
    for ((&qubit, place), &ptype) in operation.qubits.iter().zip(places).zip(&gadget.inputs) {
        if place.patch.is_none_or(|(_, held)| held != ptype) {
            let gadget = gadget.name.clone();
            return Err(LiveError::NoPatch { qubit, gadget });
        }
    }
    let free = places.iter().map(|place| place.free).max().unwrap_or(0);
    let start = operation.start.unwrap_or_else(|| free.max(next()));
    for (&qubit, place) in operation.qubits.iter().zip(places) {
        if start < place.free {
            return Err(LiveError::Busy {
                qubit,
                until: place.free,
            });
        }
    }
    match start.checked_add(gadget.cycles) {
        Some(_) => Ok(start),
        None => invalid("there is no cycle with such a high number"),
    }
}

impl Placed {
    /// To be filled by [`Self::place`].
    pub(super) fn new() -> Self {
        Self {
            id: 0,
            gadget: GadgetId::NONE,
            qubits: vec![],
            inputs: vec![],
            cycles: 0..0,
            gap: 0,
            is_inserted: false,
            tag: 0,
        }
    }

    /// Put an operation that fits behind everything on its qubits, which have these `places`, on a machine with `total` qubits.
    pub(super) fn place(
        &mut self,
        operation: &Operation<'_>,
        start: Cycle,
        library: &GadgetLibrary,
        places: &mut [Place],
        total: u64,
    ) {
        let gadget = library.get(operation.gadget).expect("an operation that fits");
        let home = &mut places[operation.home];
        self.id = home.count * total + u64::from(operation.qubits[operation.home].0) + 1;
        home.count += 1;
        self.gadget = operation.gadget;
        self.tag = operation.tag;
        self.qubits.clear();
        self.qubits.extend_from_slice(operation.qubits);
        self.cycles = start..start + gadget.cycles;
        self.inputs.clear();
        self.gap = 0;
        for place in &places[..gadget.inputs.len()] {
            let (port, _) = place.patch.expect("a patch that fits");
            self.inputs.push((place.last, port));
            self.gap += start - place.free;
        }
        for place in &mut *places {
            (place.free, place.last, place.patch) = (self.cycles.end, self.id, None);
        }
        for ((&qubit, &ptype), port) in gadget.kept.iter().zip(&gadget.outputs).zip(0..) {
            places[qubit].patch = Some((port, ptype));
        }
    }

    /// Become the next one in a run of the same idle gadget, which changes nothing but the patch of its qubit.
    pub(super) fn advance(&mut self, count: u64, total: u64) {
        let length = self.cycles.end - self.cycles.start;
        let last = self.id + (count - 1) * total;
        self.inputs[0] = (last, 0);
        self.id = last + total;
        self.cycles = self.cycles.start + count * length..self.cycles.end + count * length;
    }
}

#[cfg(test)]
#[path = "../../tests/unit/live_operation_test.rs"]
mod tests;
