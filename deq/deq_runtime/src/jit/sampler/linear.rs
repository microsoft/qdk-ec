//! Sparse GF(2) maps on packed bits.
//!
//! Without errors, a gadget's measurements and outgoing stabilizer values are a fixed linear function of its inputs and
//! free bits, in which nearly every output bit copies one or two input bits. A [`BitMap`] moves many such bits at once.
//! The few output bits that depend on many input bits, like logical readouts, take their parity a word at a time.

use std::collections::BTreeMap;

/// Adds the bits `from` of word `source`, in order, to the bits `to` of word `target`.
#[derive(Clone, Copy, Debug)]
struct Move {
    source: usize,
    target: usize,
    from: u64,
    to: u64,
}

/// Adds the parity of the bits `masks` of the words from `source` on to bit `target`.
#[derive(Debug)]
struct Parity {
    source: usize,
    target: usize,
    masks: Vec<u64>,
}

/// Adds bits to the words from `target` on, all from the same distance before them.
///
/// Word `target + k` takes the bits `masks[k]` of `(source[k + 1] << left) + (source[k] >> (64 - left))`, where `source`
/// starts at word `source`.
#[derive(Debug)]
struct Shift {
    source: usize,
    target: usize,
    left: usize,
    masks: Vec<u64>,
}

impl Shift {
    /// How many bits for each word make a shift worthwhile. Moves need two steps for a word, however many bits it has.
    const BITS_PER_WORD: usize = 16;
    /// A shift ends where the next word with bits is further away.
    const GAP: usize = 2;

    /// The shift for the sorted `terms`, whose targets are all `distance` bits behind their sources, if it is worthwhile.
    fn new(distance: usize, terms: &[(usize, usize)]) -> Option<Self> {
        let (first, last) = (terms[0].0 / 64, terms[terms.len() - 1].0 / 64);
        let source = first.checked_sub(distance / 64 + 1)?;
        let mut masks = vec![0; last + 1 - first];
        if terms.len() < masks.len() * Self::BITS_PER_WORD {
            return None;
        }
        terms.iter().for_each(|&(target, _)| toggle(&mut masks, target - first * 64));
        Some(Self {
            source,
            target: first,
            left: distance % 64,
            masks,
        })
    }
}

#[derive(Debug)]
struct Stage {
    parities: Vec<Parity>,
    shifts: Vec<Shift>,
    moves: Vec<Move>,
}

/// XORs bits of a buffer into other bits of it, one stage after the other.
#[derive(Debug, Default)]
pub(super) struct BitMap {
    stages: Vec<Stage>,
}

impl BitMap {
    /// A target bit with at least this many terms takes one [`Parity`] instead of a [`Move`] for each term.
    const MANY_TERMS: usize = 16;

    /// Append a stage that XORs bit `s` into bit `t` for every term `(t, s)`. It must not read bits that it writes.
    pub(super) fn then(&mut self, terms: impl IntoIterator<Item = (usize, usize)>) {
        let terms = cancel_pairs(terms.into_iter().collect());
        let mut parities = vec![];
        let mut by_distance: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
        let mut by_words: BTreeMap<(usize, usize), Vec<(usize, usize)>> = BTreeMap::new();
        for row in terms.chunk_by(|a, b| a.0 == b.0) {
            if row.len() >= Self::MANY_TERMS {
                let (first, last) = (row[0].1 / 64, row[row.len() - 1].1 / 64);
                let mut masks = vec![0; last + 1 - first];
                row.iter().for_each(|&(_, source)| toggle(&mut masks, source - first * 64));
                parities.push(Parity {
                    source: first,
                    target: row[0].0,
                    masks,
                });
            } else {
                for &(target, source) in row {
                    match target.checked_sub(source) {
                        Some(distance) => by_distance.entry(distance).or_default().push((target, source)),
                        None => by_words.entry((target / 64, source / 64)).or_default().push((target, source)),
                    }
                }
            }
        }
        let mut shifts = vec![];
        for (distance, terms) in by_distance {
            for run in terms.chunk_by(|a, b| b.0 / 64 - a.0 / 64 <= Shift::GAP) {
                if let Some(shift) = Shift::new(distance, run) {
                    shifts.push(shift);
                    continue;
                }
                for &(target, source) in run {
                    by_words.entry((target / 64, source / 64)).or_default().push((target, source));
                }
            }
        }
        by_words.values_mut().for_each(|terms| terms.sort_unstable());
        self.stages.push(Stage {
            parities,
            shifts,
            moves: by_words.values().flat_map(|terms| moves(terms)).collect(),
        });
    }

    pub(super) fn apply(&self, words: &mut [u64]) {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("bmi2") {
            // SAFETY: the CPU supports BMI2.
            unsafe { apply_x86(self, words) };
            return;
        }
        self.apply_with(words, transfer);
    }

    #[inline(always)]
    #[allow(
        clippy::inline_always,
        reason = "the caller's processor features apply only to inlined code"
    )]
    fn apply_with(&self, words: &mut [u64], transfer: impl Fn(u64, u64, u64) -> u64) {
        for stage in &self.stages {
            for parity in &stage.parities {
                let source = &words[parity.source..][..parity.masks.len()];
                let bits = source
                    .iter()
                    .zip(&parity.masks)
                    .fold(0, |sum, (word, mask)| sum ^ (word & mask));
                words[parity.target / 64] ^= u64::from(bits.count_ones() & 1) << (parity.target & 63);
            }
            for shift in &stage.shifts {
                let Shift {
                    source, target, left, ..
                } = *shift;
                for (index, mask) in shift.masks.iter().enumerate() {
                    let low = words[source + index] >> 1 >> (63 - left);
                    words[target + index] ^= ((words[source + index + 1] << left) + low) & mask;
                }
            }
            for step in &stage.moves {
                words[step.target] ^= transfer(words[step.source], step.from, step.to);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
fn apply_x86(map: &BitMap, words: &mut [u64]) {
    use std::arch::x86_64::{_pdep_u64, _pext_u64};
    map.apply_with(words, |word, from, to| _pdep_u64(_pext_u64(word, from), to));
}

/// The bits `from` of `word`, in order, at the positions `to`.
fn transfer(word: u64, mut from: u64, mut to: u64) -> u64 {
    let mut result = 0;
    while from != 0 {
        if word & from.isolate_lowest_one() != 0 {
            result |= to.isolate_lowest_one();
        }
        from &= from - 1;
        to &= to - 1;
    }
    result
}

/// The moves for `terms`, sorted `(target, source)` bits in one pair of words.
///
/// A move keeps the order of its bits, so each one takes an increasing sequence.
fn moves(terms: &[(usize, usize)]) -> Vec<Move> {
    let mut last: Vec<(usize, usize)> = vec![];
    let mut moves: Vec<Move> = vec![];
    for &(target, source) in terms {
        let chain = last.iter().position(|&(t, s)| t < target && s < source).unwrap_or_else(|| {
            last.push((target, source));
            moves.push(Move {
                source: source / 64,
                target: target / 64,
                from: 0,
                to: 0,
            });
            last.len() - 1
        });
        last[chain] = (target, source);
        moves[chain].from |= 1 << (source & 63);
        moves[chain].to |= 1 << (target & 63);
    }
    moves
}

/// Sort `items` and remove pairs of equal ones.
pub(super) fn cancel_pairs<T: Ord + Copy>(mut items: Vec<T>) -> Vec<T> {
    cancel_pairs_in_place(&mut items);
    items
}

pub(super) fn cancel_pairs_in_place<T: Ord + Copy>(items: &mut Vec<T>) {
    items.sort_unstable();
    let mut kept = 0;
    for index in 0..items.len() {
        if kept > 0 && items[kept - 1] == items[index] {
            kept -= 1;
        } else {
            items[kept] = items[index];
            kept += 1;
        }
    }
    items.truncate(kept);
}

/// The positions of the bits that are 1.
pub(super) fn ones(words: &[u64]) -> impl Iterator<Item = usize> + '_ {
    words.iter().enumerate().flat_map(|(index, &word)| {
        let mut rest = word;
        std::iter::from_fn(move || {
            let bit = rest.trailing_zeros() as usize;
            rest &= rest.wrapping_sub(1);
            (bit < 64).then_some(index * 64 + bit)
        })
    })
}

pub(super) fn bit(words: &[u64], index: usize) -> u8 {
    (words[index / 64] >> (index & 63) & 1) as u8
}

pub(super) fn toggle(words: &mut [u64], index: usize) {
    words[index / 64] ^= 1 << (index & 63);
}

#[cfg(test)]
#[path = "../../../tests/unit/sampler_linear_test.rs"]
mod tests;
