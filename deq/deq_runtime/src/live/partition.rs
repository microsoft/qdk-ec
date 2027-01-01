//! Some qubits of a machine, simulated by one thread.

use super::library::GadgetLibrary;
use super::operation::{Operation, Place, Placed, Placing, Qubit};
use super::work::{Delivery, Observer, Patches, Received, Work};
use super::{LiveError, Result, invalid};
use crate::misc::clock::{Clock, Cycle};
use std::sync::Arc;

/// How the qubits of a machine are divided.
#[derive(Clone, Debug)]
pub struct Layout {
    /// The qubits of every partition. Together, they are those from 0 on, each of them once.
    pub partitions: Vec<Vec<Qubit>>,
    /// How many operations a partition can have on their way, from their request until their last outcomes are delivered. Idle
    /// gadgets that are inserted do not count.
    pub capacity: usize,
}

impl Layout {
    /// Partitions with room for 1,024 operations each.
    #[must_use]
    pub fn new(partitions: Vec<Vec<Qubit>>) -> Self {
        Self {
            partitions,
            capacity: 1024,
        }
    }
}

/// The number of qubits, if these partitions have each of them once.
pub(super) fn total(partitions: &[Vec<Qubit>]) -> Result<usize> {
    let mut qubits: Vec<Qubit> = partitions.iter().flatten().copied().collect();
    qubits.sort_unstable();
    if qubits.iter().map(|qubit| qubit.index()).ne(0..qubits.len()) {
        return invalid("the partitions need the qubits from 0 on, each of them once");
    }
    Ok(qubits.len())
}

/// Some qubits of a machine, for one thread.
///
/// A partition does nothing by itself, and never waits for another thread. Its thread calls in turn [`Self::apply`] for what the
/// program wants, [`Self::turn`] to sample, and [`Self::receive`] for outcomes.
///
/// If the thread of a partition panics, or drops it with operations that are not sampled, this stops the others with an error.
///
/// ```
/// # fn example(library: &deq_runtime::jit::JitLibrary) -> deq_runtime::live::Result<()> {
/// use deq_runtime::live::{GadgetLibrary, Layout, Operation, Partition, Qubit};
/// use deq_runtime::misc::clock::Clock;
/// use std::sync::Arc;
/// use std::time::{Duration, Instant};
///
/// let library = Arc::new(GadgetLibrary::new(library, 42)?);
/// let clock = Clock::stopped(Duration::from_micros(1));
/// let layout = Layout::new(vec![vec![Qubit(0)]]);
/// let mut partitions = Partition::divide(&layout, &clock, |_| (Arc::clone(&library), ()))?;
/// let partition = &mut partitions[0];
/// clock.start(Instant::now()); // everything is ready
/// for gadget in ["Prepare", "Measure"] {
///     partition.apply(&Operation::new(library.gadget(gadget)?, &[Qubit(0)]))?;
/// }
/// while partition.is_busy() {
///     partition.turn()?;
///     partition.receive(|delivery| println!("{:?}: {:x?}", delivery.placed.cycles, delivery.words));
/// }
/// # Ok(())
/// # }
/// ```
pub struct Partition<O = ()> {
    library: Arc<GadgetLibrary>,
    clock: Clock,
    patches: Arc<Patches>,
    capacity: usize,
    /// By qubit, for those that are here.
    places: Vec<Option<Place>>,
    work: Work,
    observer: O,
    placing: Placing,
}

impl<O: Observer> Partition<O> {
    /// Divide a new machine into partitions, in the order of `layout`.
    ///
    /// `equip` gets the number of a partition and returns its library and its observer. The libraries can be copies, but they need
    /// the same gadgets, descriptions and seed.
    ///
    /// # Errors
    /// Returns an error if the layout does not have every qubit once.
    pub fn divide(
        layout: &Layout,
        clock: &Clock,
        mut equip: impl FnMut(usize) -> (Arc<GadgetLibrary>, O),
    ) -> Result<Vec<Self>> {
        let total = total(&layout.partitions)?;
        let patches = Patches::new(total);
        let Layout {
            partitions: parts,
            capacity,
        } = layout;
        let partitions = parts.iter().enumerate().map(|(index, qubits)| {
            let (library, observer) = equip(index);
            let mut places = vec![None; total];
            for qubit in qubits {
                places[qubit.index()] = Some(Place::default());
            }
            Self {
                library,
                clock: clock.clone(),
                patches: Arc::clone(&patches),
                capacity: *capacity,
                places,
                work: Work::new(Arc::clone(&patches)),
                observer,
                placing: Placing::default(),
            }
        });
        Ok(partitions.collect())
    }

    /// Give an operation its place in the program, after all earlier ones on its qubits. It cannot be withdrawn.
    ///
    /// # Errors
    /// Returns an error if the operation does not fit, if a qubit is busy or not here, or if too many operations are on their way.
    /// Nothing has changed then.
    pub fn apply(&mut self, operation: &Operation<'_>) -> Result<&Placed> {
        self.patches.check()?;
        let (places, library) = (&self.places, &self.library);
        let place = |qubit: Qubit| places[qubit.index()].ok_or(LiveError::Elsewhere(qubit));
        self.placing
            .find(operation, library, places.len(), place, || self.clock.next())?;
        if self.work.len() >= self.capacity {
            return Err(LiveError::Full);
        }
        let places = self.placing.take(operation, |operation, start, places, idles| {
            self.work.add(operation, start, library, places, idles);
        });
        for (qubit, &place) in operation.qubits.iter().zip(places) {
            self.places[qubit.index()] = Some(place);
        }
        Ok(self.work.last())
    }

    /// Whether there is room for so many operations.
    ///
    /// A program that waits for room has to go on with [`Self::turn`] and [`Self::receive`] meanwhile.
    #[must_use]
    pub fn has_room(&self, operations: usize) -> bool {
        self.work.len() + operations <= self.capacity
    }

    /// Whether operations are on their way.
    #[must_use]
    pub fn is_busy(&self) -> bool {
        self.work.len() > 0
    }

    /// The first cycle of all operations that are not sampled, whatever they wait for. What was due before and up to this cycle
    /// has been delivered by [`Self::receive`]. A thread that is behind the clock can sample before anything else.
    #[must_use]
    pub fn unsampled(&self) -> Option<Cycle> {
        self.work.unsampled()
    }

    /// The first cycle that no operation on a qubit takes.
    ///
    /// # Errors
    /// Returns an error if the qubit is not here.
    pub fn free(&self, qubit: Qubit) -> Result<Cycle> {
        self.place(qubit).map(|place| place.free)
    }

    fn place(&self, qubit: Qubit) -> Result<Place> {
        let place = self.places.get(qubit.index()).copied().flatten();
        place.ok_or(LiveError::Elsewhere(qubit))
    }

    /// Sample one operation: of those whose patches are there, the one that begins first. Returns whether there was one.
    ///
    /// Inserted idle gadgets are sampled at most 256 cycles before they begin, and only if their outcomes are received.
    ///
    /// # Errors
    /// Returns an error if the values stated for the readouts are impossible, or if another partition had an error. The machine
    /// has then stopped.
    pub fn turn(&mut self) -> Result<bool> {
        self.patches.check()?;
        let result = self.work.sample(&self.library, &self.clock, &mut self.observer);
        if let Err(error) = &result {
            self.patches.fail(error.to_string());
        }
        result
    }

    /// Pass on all outcomes that are due and sampled, in the order of their cycles and then of the program.
    pub fn receive(&mut self, each: impl FnMut(&Delivery<'_>)) -> Received {
        self.work.deliver(&self.library, &self.clock, each)
    }

    /// The clock of this partition. A program on the same thread should use it, too: another clone can begin a cycle some nanoseconds
    /// earlier or later, and then the program does not see the outcomes that it expects at once.
    #[must_use]
    pub fn clock(&self) -> &Clock {
        &self.clock
    }

    /// The observer.
    #[must_use]
    pub fn observer(&self) -> &O {
        &self.observer
    }

    /// The observer.
    pub fn observer_mut(&mut self) -> &mut O {
        &mut self.observer
    }
}

impl<O> Drop for Partition<O> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.patches.fail("the thread of a partition has panicked");
        } else if self.work.has_unsampled() {
            self.patches
                .fail("a partition has ended with operations that it had not sampled");
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/live_partition_test.rs"]
mod tests;
