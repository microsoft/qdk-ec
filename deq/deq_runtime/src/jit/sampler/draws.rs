//! Random numbers for the errors of a gadget, several at a time.
//!
//! The logarithm of a random number gives the distance to the next error. An approximation, computed for
//! several numbers at once, almost always settles which integer that is. The other cases, a share of about 3e-11 / p
//! for errors with probability p, take the exact logarithm, so the outcomes do not depend on the approximation.

use rand::Rng;
use rand_xoshiro::Xoshiro256PlusPlus;

const BATCH: usize = 8;
/// Bounds the relative error of the approximate distance, with room to spare.
const TOLERANCE: f64 = 1.0 / (1_u64 << 36) as f64;
/// Distances from here on mean that no error follows. They are cut off, so that a caller can add them to a position.
const FAR: f64 = 4.0e18;

/// A number in `[0, 1)` from the upper 53 bits of `word`.
pub(super) fn uniform(word: u64) -> f64 {
    (word >> 11) as f64 * (1.0 / (1_u64 << 53) as f64)
}

/// Which of several mutually exclusive alternatives with these `probabilities` happens for a uniform `draw`, if any.
///
/// A probability that is not a number, and all after it, never happen.
pub(super) fn happening(mut probabilities: impl Iterator<Item = f64>, draw: f64) -> Option<usize> {
    let mut cumulative = 0.0;
    probabilities.position(|probability| {
        cumulative += probability;
        draw < cumulative
    })
}

/// The first alternative whose cumulative probability exceeds `draw`, or else the last one.
pub(super) fn choose(cumulative: &[f64], draw: f64) -> usize {
    let all_but_last = &cumulative[..cumulative.len() - 1];
    // Without a branch, which nobody could predict.
    all_but_last.iter().map(|&cumulative| usize::from(cumulative <= draw)).sum()
}

/// A probability class: errors that all happen with probability `p`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Rate {
    /// `ln(1 - p)`.
    log_complement: f64,
    inverse: f64,
}

impl Rate {
    pub(super) fn new(probability: f64) -> Self {
        let log_complement = (-probability).ln_1p();
        Self {
            log_complement,
            inverse: 1.0 / log_complement,
        }
    }

    fn is_certain(self) -> bool {
        self.log_complement == f64::NEG_INFINITY
    }

    /// Failures before the next success of a Bernoulli(p) sequence.
    #[cfg(test)]
    pub(super) fn failures(self, rng: &mut Xoshiro256PlusPlus) -> u64 {
        if self.is_certain() { 0 } else { self.exact(rng.next_u64()) }
    }

    fn exact(self, word: u64) -> u64 {
        let draw = ((1.0 - uniform(word)).ln() / self.log_complement).floor();
        if draw >= FAR { u64::MAX / 2 } else { draw as u64 }
    }

    /// [`Self::exact`] of a word if `log`, which approximates `ln(1 - uniform(word))`, settles it.
    fn approximate(self, log: f64) -> Option<u64> {
        let distance = log * self.inverse;
        let (low, high) = (distance * (1.0 - TOLERANCE), distance * (1.0 + TOLERANCE));
        // A conversion to a signed integer takes fewer instructions than to an unsigned one. Distances above 2^63 all become
        // the largest integer, and those close to it are never settled.
        let (low, high) = (low as i64, high as i64);
        (low == high && low != i64::MAX).then_some(low.cast_unsigned())
    }
}

/// The numbers of a generator in their order, with approximate logarithms.
pub(super) struct Draws {
    rng: Xoshiro256PlusPlus,
    words: [u64; BATCH],
    logs: [f64; BATCH],
    next: usize,
}

impl Draws {
    pub(super) fn new(rng: Xoshiro256PlusPlus) -> Self {
        Self {
            rng,
            words: [0; BATCH],
            logs: [0.0; BATCH],
            next: BATCH,
        }
    }

    fn advance(&mut self) -> usize {
        if self.next == BATCH {
            self.words.fill_with(|| self.rng.next_u64());
            self.logs = logs(&self.words);
            self.next = 0;
        }
        self.next += 1;
        self.next - 1
    }

    pub(super) fn word(&mut self) -> u64 {
        let index = self.advance();
        self.words[index]
    }

    pub(super) fn uniform(&mut self) -> f64 {
        uniform(self.word())
    }

    /// [`Rate::failures`] on this sequence.
    pub(super) fn failures(&mut self, rate: Rate) -> u64 {
        if rate.is_certain() {
            return 0;
        }
        let index = self.advance();
        rate.approximate(self.logs[index])
            .unwrap_or_else(|| rate.exact(self.words[index]))
    }
}

/// Approximations of `ln(1 - uniform(word))`.
fn logs(words: &[u64; BATCH]) -> [f64; BATCH] {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU supports AVX2.
        return unsafe { logs_avx2(words) };
    }
    logs_portable(words)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn logs_avx2(words: &[u64; BATCH]) -> [f64; BATCH] {
    logs_portable(words)
}

#[inline(always)]
#[allow(
    clippy::inline_always,
    reason = "the caller's processor features apply only to inlined code"
)]
fn logs_portable(words: &[u64; BATCH]) -> [f64; BATCH] {
    const ONE: u64 = 0x3ff0_0000_0000_0000;
    /// The square root of 1/2.
    const LEAST: u64 = 0x3fe6_a09e_667f_3bcd;
    const MANTISSA: u64 = (1 << 52) - 1;
    /// 2^52 and 2^84, whose last mantissa bits hold small integers and small multiples of 2^32.
    const LOW: u64 = 0x4330_0000_0000_0000;
    const HIGH: u64 = 0x4530_0000_0000_0000;
    /// 2^84 + 2^52.
    const OFFSET: f64 = f64::from_bits(0x4530_0000_0010_0000);
    words.map(|word| {
        // `uniform(word)` without the conversion to a float, which AVX2 cannot do for several numbers at once.
        let bits = word >> 11;
        let (high, low) = (
            f64::from_bits(HIGH + (bits >> 32)),
            f64::from_bits(LOW + (bits & 0xffff_ffff)),
        );
        let uniform = ((high - OFFSET) + low) * (1.0 / (1_u64 << 53) as f64);
        let shifted = (1.0 - uniform).to_bits() + (ONE - LEAST);
        // The number is 2^exponent (1 + f) with 1 + f between LEAST and twice that.
        let exponent = f64::from_bits(LOW + (shifted >> 52)) - f64::from_bits(LOW + 1023);
        let f = f64::from_bits((shifted & MANTISSA) + LEAST) - 1.0;
        // ln(1 + f) = 2 atanh(s) = 2 s + 2/3 s^3 + 2/5 s^5 + ... + 2/13 s^13, where s^2 < 0.0295.
        let s = f / (2.0 + f);
        let z = s * s;
        let (z2, term) = (z * z, |k: u32| 2.0 / f64::from(2 * k + 1));
        let series = (term(1) + z * term(2)) + z2 * ((term(3) + z * term(4)) + z2 * (term(5) + z * term(6)));
        exponent * std::f64::consts::LN_2 + s * (2.0 + z * series)
    })
}

#[cfg(test)]
#[path = "../../../tests/unit/sampler_draws_test.rs"]
mod tests;
