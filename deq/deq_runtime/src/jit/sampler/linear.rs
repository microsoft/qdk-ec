//! Sparse GF(2) maps on packed bits, applied a word at a time.
//!
//! Without errors, a gadget's measurements and outgoing stabilizer values are a fixed linear function of
//! its inputs and free bits, in which nearly every output bit copies one or two input bits. A [`BitMap`]
//! moves up to 64 such bits per step, so the cost grows with the number of words and not of bits.

/// Copies the bits `from` of word `source`, in order, to the bits `to` of word `target`.
#[derive(Clone, Copy, Debug)]
struct Move {
    source: u32,
    target: u32,
    from: u64,
    to: u64,
}

/// XORs source bits into target bits.
#[derive(Clone, Debug, Default)]
pub(super) struct BitMap {
    moves: Vec<Move>,
}

impl BitMap {
    /// The map that XORs source bit `s` into target bit `t` for every term `(t, s)`.
    pub(super) fn new(terms: impl IntoIterator<Item = (usize, usize)>) -> Self {
        let mut terms: Vec<(usize, usize)> = terms.into_iter().collect();
        terms.sort_unstable_by_key(|&(target, source)| (target / 64, source / 64, target, source));
        let mut moves = vec![];
        for group in terms.chunk_by(|a, b| (a.0 / 64, a.1 / 64) == (b.0 / 64, b.1 / 64)) {
            // Extracting and depositing bits keeps their order, so each move takes an increasing sequence.
            let mut last: Vec<(usize, usize)> = vec![];
            let first = moves.len();
            for &(target, source) in group {
                let chain = last.iter().position(|&(t, s)| t < target && s < source).unwrap_or_else(|| {
                    last.push((0, 0));
                    moves.push(Move {
                        source: u32::try_from(source / 64).expect("fewer than 2^38 bits"),
                        target: u32::try_from(target / 64).expect("fewer than 2^38 bits"),
                        from: 0,
                        to: 0,
                    });
                    last.len() - 1
                });
                last[chain] = (target, source);
                moves[first + chain].from |= 1 << (source & 63);
                moves[first + chain].to |= 1 << (target & 63);
            }
        }
        Self { moves }
    }

    /// Append `later`, which [`Self::apply_within`] applies after this map.
    pub(super) fn then(&mut self, later: Self) {
        self.moves.extend(later.moves);
    }

    /// XOR the mapped bits of `source` into `target`.
    pub(super) fn apply(&self, source: &[u64], target: &mut [u64]) {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("bmi2") {
            // SAFETY: the CPU supports BMI2.
            unsafe { bmi2::apply(&self.moves, source, target) };
            return;
        }
        for step in &self.moves {
            target[step.target as usize] ^= transfer(source[step.source as usize], step.from, step.to);
        }
    }

    /// XOR mapped bits of `words` into `words`, one move after the other.
    pub(super) fn apply_within(&self, words: &mut [u64]) {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("bmi2") {
            // SAFETY: the CPU supports BMI2.
            unsafe { bmi2::apply_within(&self.moves, words) };
            return;
        }
        for step in &self.moves {
            words[step.target as usize] ^= transfer(words[step.source as usize], step.from, step.to);
        }
    }
}

/// The bits `from` of `word`, in order, at the positions `to`.
fn transfer(word: u64, mut from: u64, mut to: u64) -> u64 {
    let mut result = 0;
    while from != 0 {
        if word & from & from.wrapping_neg() != 0 {
            result |= to & to.wrapping_neg();
        }
        from &= from - 1;
        to &= to - 1;
    }
    result
}

#[cfg(target_arch = "x86_64")]
mod bmi2 {
    use super::Move;
    use std::arch::x86_64::{_pdep_u64, _pext_u64};

    #[target_feature(enable = "bmi2")]
    pub(super) fn apply(moves: &[Move], source: &[u64], target: &mut [u64]) {
        for step in moves {
            target[step.target as usize] ^= _pdep_u64(_pext_u64(source[step.source as usize], step.from), step.to);
        }
    }

    #[target_feature(enable = "bmi2")]
    pub(super) fn apply_within(moves: &[Move], words: &mut [u64]) {
        for step in moves {
            words[step.target as usize] ^= _pdep_u64(_pext_u64(words[step.source as usize], step.from), step.to);
        }
    }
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
