//! Some qubits of a machine, simulated by one thread.

use super::exchange::Exchange;
use super::library::GadgetLibrary;
use super::operation::{Operation, Place, Placed, Placing, Qubit};
use super::work::{Delivery, Observer, Patches, Received, Work};
use super::{LiveError, Result, invalid};
use crate::misc::clock::{Clock, Cycle};
use std::sync::Arc;
use std::task::Poll;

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
/// To drop a partition ends its program. What it has decided before stays valid, and whoever asks for more gets an error instead of
/// waiting for it. If its thread panics or if it has operations that are not sampled, this stops all others with an error.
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
    exchange: Exchange,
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
        let exchanges = Exchange::all(parts.len(), total);
        let partitions = parts.iter().zip(exchanges).enumerate().map(|(index, (qubits, exchange))| {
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
                exchange,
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
    /// has been delivered by [`Self::receive`].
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

    /// Say that the program has decided about all qubits that it hands over up to `cycle`, never to go back.
    ///
    /// Partitions at later cycles wait for this, so a program has to say it in every cycle, for the highest cycle that is true. This
    /// is at least the present one. If it always needs some cycles to react, it is as many cycles more, and [`Cycle::MAX`] if it hands
    /// over nothing more.
    pub fn reach(&mut self, cycle: Cycle) {
        self.exchange.reach(cycle);
    }

    /// Give a qubit, with its patch, to the partition `to`, which has it from the cycle `at` on. This has to be a later cycle than
    /// those that are decided, and it can be any: the end of an operation is known when it begins.
    ///
    /// # Errors
    /// Returns an error if the qubit is not here or an operation still takes it then, if it is too late for this cycle, or if
    /// another partition had an error. Nothing has changed then.
    pub fn hand_over(&mut self, qubit: Qubit, to: usize, at: Cycle) -> Result<()> {
        self.patches.check()?;
        let place = self.place(qubit)?;
        if at < place.free {
            return Err(LiveError::Busy {
                qubit,
                until: place.free,
            });
        }
        self.exchange.hand_over(qubit, to, at, place)?;
        self.places[qubit.index()] = None;
        Ok(())
    }

    /// Whether a qubit arrives from the partition `from` by the cycle `by`, and then in which cycle. In this case, it belongs to this
    /// partition now, but until that cycle, its patch can only idle.
    ///
    /// Pending if the other partition has not decided up to `by`. Meanwhile, the thread has to go on with [`Self::turn`] and
    /// [`Self::receive`]. The answer does not depend on how far the other one is. This partition must have decided up to `by`, too;
    /// see [`Self::reach`].
    ///
    /// # Errors
    /// Returns an error if this partition has not decided up to `by`, if `from` is not another partition or has ended before it has
    /// decided this, if the qubit is here but comes from another partition than `from`, or if another partition had an error.
    ///
    /// # Panics
    /// Panics if the machine does not have the qubit.
    pub fn arrival(&mut self, qubit: Qubit, from: usize, by: Cycle) -> Result<Poll<Option<Cycle>>> {
        self.patches.check()?;
        let arrival = self.exchange.arrival(qubit, from, by)?;
        Ok(arrival.map(|arrival| {
            let (cycle, place) = arrival?;
            self.places[qubit.index()] = Some(place);
            Some(cycle)
        }))
    }

    /// Sample one operation: of those whose patches are there, the one that begins first. Returns whether there was one.
    ///
    /// Inserted idle gadgets are sampled at most 256 cycles before they begin, and only if their outcomes are received.
    ///
    /// # Errors
    /// Returns an error if the values stated for the readouts are impossible, or if another partition had an error. The machine
    /// has then stopped.
    pub fn turn(&mut self) -> Result<bool> {
        self.turn_until(Cycle::MAX)
    }

    /// Like [`Self::turn`], but only for operations that begin by the cycle `last`.
    ///
    /// Several operations can begin in a cycle. A thread can sample all of them before it receives outcomes and, when it has to
    /// wait for patches of other partitions, receive outcomes before it goes on with later ones.
    ///
    /// # Errors
    /// Returns an error like [`Self::turn`].
    pub fn turn_until(&mut self, last: Cycle) -> Result<bool> {
        self.patches.check()?;
        let result = self.work.sample(&self.library, &self.clock, last, &mut self.observer);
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
        } else {
            self.exchange.end();
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/live_partition_test.rs"]
mod tests;
