//! Qubits that change their partition.
//!
//! Partitions do not wait for each other after every cycle, so they can be at different cycles. Each of them says up to which cycle
//! it has decided about the qubits that it hands over. So another one can find out whether it gets a qubit by a certain cycle as
//! soon as the present owner has decided up to this cycle, and nothing that the owner does later can change the answer.

use super::operation::{Place, Qubit};
use super::{LiveError, Result, invalid};
use crate::misc::clock::Cycle;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::task::Poll;

#[repr(align(128))]
#[derive(Default)]
struct Progress {
    /// Up to which cycle a partition has decided.
    reached: AtomicU64,
    /// It never decides about more.
    has_ended: AtomicBool,
}

/// The way of a qubit to another partition. There is at most one at a time, as nobody can give it on before it has arrived.
#[repr(align(128))]
struct Way {
    /// It does not arrive before this cycle, so nobody has to look at the rest earlier. [`Cycle::MAX`] if it is not on its way.
    first: AtomicU64,
    arrival: Mutex<Option<Arrival>>,
}

struct Arrival {
    from: usize,
    to: usize,
    at: Cycle,
    place: Place,
}

struct Shared {
    progress: Box<[Progress]>,
    ways: Box<[Way]>,
}

/// The view of one partition.
pub(super) struct Exchange {
    index: usize,
    reached: Cycle,
    shared: Arc<Shared>,
}

impl Way {
    fn new() -> Self {
        Self {
            first: AtomicU64::new(Cycle::MAX),
            arrival: Mutex::new(None),
        }
    }
}

impl Exchange {
    /// For `partitions` partitions of a machine with `qubits` qubits.
    pub(super) fn all(partitions: usize, qubits: usize) -> impl Iterator<Item = Self> {
        let shared = Arc::new(Shared {
            progress: (0..partitions).map(|_| Progress::default()).collect(),
            ways: (0..qubits).map(|_| Way::new()).collect(),
        });
        (0..partitions).map(move |index| Self {
            index,
            reached: 0,
            shared: Arc::clone(&shared),
        })
    }

    /// This partition has decided up to `cycle`.
    pub(super) fn reach(&mut self, cycle: Cycle) {
        if cycle <= self.reached {
            return;
        }
        self.reached = cycle;
        // Whoever reads this finds everything that was handed over before.
        self.shared.progress[self.index].reached.store(cycle, Ordering::Release);
    }

    /// This partition does not decide anything more.
    pub(super) fn end(&mut self) {
        self.shared.progress[self.index].has_ended.store(true, Ordering::Release);
    }

    fn progress(&self, partition: usize) -> Result<&Progress> {
        match self.shared.progress.get(partition) {
            Some(progress) if partition != self.index => Ok(progress),
            _ => invalid(format!("{partition} is not another partition")),
        }
    }

    pub(super) fn hand_over(&mut self, qubit: Qubit, to: usize, at: Cycle, place: Place) -> Result<()> {
        self.progress(to)?;
        if at <= self.reached {
            let (qubit, reached) = (qubit.0, self.reached);
            return invalid(format!(
                "qubit {qubit} cannot arrive in cycle {at}, as everything is decided up to cycle {reached}"
            ));
        }
        let way = &self.shared.ways[qubit.index()];
        *way.arrival.lock().unwrap_or_else(PoisonError::into_inner) = Some(Arrival {
            from: self.index,
            to,
            at,
            place,
        });
        way.first.store(at, Ordering::Release);
        Ok(())
    }

    /// Returns the cycle in which a qubit arrives, and its place, if this is not after the cycle `by`. Pending if that is not certain.
    pub(super) fn arrival(&mut self, qubit: Qubit, from: usize, by: Cycle) -> Result<Poll<Option<(Cycle, Place)>>> {
        let progress = self.progress(from)?;
        if by > self.reached {
            // Otherwise, partitions could wait for each other.
            let reached = self.reached;
            return invalid(format!(
                "who asks about cycle {by} has to decide up to it first, and not only to cycle {reached}"
            ));
        }
        // In this order: after its end, it reaches nothing more.
        let has_ended = progress.has_ended.load(Ordering::Acquire);
        let is_decided = progress.reached.load(Ordering::Acquire) >= by;
        if !is_decided && !has_ended {
            return Ok(Poll::Pending);
        }
        let way = &self.shared.ways[qubit.index()];
        if way.first.load(Ordering::Acquire) > by && is_decided {
            return Ok(Poll::Ready(None));
        }
        let mut arrival = way.arrival.lock().unwrap_or_else(PoisonError::into_inner);
        let is_own = arrival.as_ref().is_some_and(|arrival| arrival.to == self.index);
        if !is_decided && !is_own {
            return Err(LiveError::Stopped(format!(
                "partition {from} has ended and never hands over qubit {}",
                qubit.0
            )));
        }
        if let Some(Arrival { from: owner, .. }) = arrival.as_ref().filter(|arrival| is_own && arrival.from != from) {
            return invalid(format!(
                "qubit {} comes from partition {owner}, and not from partition {from}",
                qubit.0
            ));
        }
        // Others can have changed it since the look at its first cycle, so this one decides.
        let own = arrival.take_if(|arrival| is_own && arrival.at <= by);
        if own.is_some() {
            way.first.store(Cycle::MAX, Ordering::Relaxed);
        }
        Ok(Poll::Ready(own.map(|arrival| (arrival.at, arrival.place))))
    }
}

#[cfg(test)]
#[path = "../../tests/unit/live_exchange_test.rs"]
mod tests;
