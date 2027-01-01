//! What a machine returns.

use super::operation::{Placed, Qubit};
use crate::misc::clock::Cycle;
use std::time::Duration;

/// The outcomes of an operation, after its last cycle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Outcomes {
    pub placed: Placed,
    /// 64 per word, with the first in the least significant bit.
    pub words: Vec<u64>,
    /// Which of them belong to lost atoms, in the same way.
    pub lost: Vec<u64>,
    /// For how long the latest of them had been due when they were sampled.
    pub late: Duration,
    /// Those of the idle gadgets in which its patches have waited for it; see [`Self::all`].
    pub inserted: Vec<Idling>,
}

impl Outcomes {
    /// The outcomes of every idle gadget in which the patches have waited, and then those of the operation itself. Those of each
    /// qubit are in the order of their cycles.
    pub fn all(&self) -> impl Iterator<Item = Self> {
        let own = Self {
            inserted: vec![],
            ..self.clone()
        };
        self.inserted.iter().flat_map(Idling::iter).chain([own])
    }

    /// How many idle gadgets were inserted.
    #[must_use]
    pub fn idles(&self) -> u64 {
        self.inserted.iter().map(|idling| idling.count).sum()
    }
}

/// A patch that waits, in a row of equal idle gadgets, with the outcomes of all of them.
///
/// A patch can wait for very many cycles. This needs memory for the outcomes only.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Idling {
    first: Placed,
    /// The next gadget has an id that is higher by so much.
    step: u64,
    count: u64,
    /// The words of all gadgets, one after the other.
    words: Vec<u64>,
    /// The same, or nothing as long as no atom is lost.
    lost: Vec<u64>,
    late: Duration,
}

impl Idling {
    /// The qubit on which the patch waits.
    #[must_use]
    pub fn qubit(&self) -> Qubit {
        self.first.qubits[0]
    }

    /// The cycles of all gadgets.
    #[must_use]
    pub fn cycles(&self) -> std::ops::Range<Cycle> {
        let length = self.first.cycles.end - self.first.cycles.start;
        self.first.cycles.start..self.first.cycles.end + (self.count - 1) * length
    }

    /// The outcomes of each gadget, all of them with the delay of the latest one.
    pub fn iter(&self) -> impl Iterator<Item = Outcomes> {
        let size = self.words.len() / usize::try_from(self.count).expect("outcomes that are in memory");
        (0..self.count).map(move |index| {
            let mut placed = self.first.clone();
            if index > 0 {
                placed.advance(index, self.step);
            }
            let own = index as usize * size..(index as usize + 1) * size;
            Outcomes {
                placed,
                words: self.words[own.clone()].to_vec(),
                lost: self.lost.get(own).map_or_else(|| vec![0; size], <[u64]>::to_vec),
                late: self.late,
                inserted: vec![],
            }
        })
    }

    /// Add a gadget to those that it follows, on a machine with `step` qubits.
    pub(super) fn add(all: &mut Vec<Self>, placed: &Placed, words: &[u64], lost: &[u64], late: Duration, step: u64) {
        let is_next =
            |last: &&mut Self| last.first.gadget == placed.gadget && last.first.id + last.count * step == placed.id;
        let position = all.iter_mut().rposition(|last| is_next(&last));
        let idling = if let Some(position) = position {
            &mut all[position]
        } else {
            all.push(Self {
                first: placed.clone(),
                step,
                count: 0,
                words: vec![],
                lost: vec![],
                late,
            });
            all.last_mut().expect("the new one")
        };
        if !idling.lost.is_empty() || lost.iter().any(|&word| word != 0) {
            idling.lost.resize(idling.words.len(), 0);
            idling.lost.extend_from_slice(lost);
        }
        idling.words.extend_from_slice(words);
        idling.count += 1;
        idling.late = idling.late.max(late);
    }
}

#[cfg(test)]
#[path = "../../tests/unit/live_outcomes_test.rs"]
mod tests;
